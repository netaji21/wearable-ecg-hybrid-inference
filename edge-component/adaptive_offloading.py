"""
Hybrid + edge ECG inference pipeline with network-aware adaptive routing.

This is the primary contribution of the project. It implements both the
edge-only baseline and the hybrid adaptive system, selected at runtime by
the --pipeline flag. Both flow through the same code path; the difference
is one early return in route_decision() (see below).

High-level flow for each ECG window:

    1. Always run the edge model first (fast, ~0.4 ms on a laptop).
    2. Convert the edge probability to a severity zone: low / medium / high.
    3. Sample live network state: latency, bandwidth, connectivity, CPU load.
    4. Apply the routing policy:
         low severity                  -> keep edge result (skip cloud)
         high severity + network OK    -> escalate to cloud
         high severity + network DOWN  -> edge FALLBACK   <-- our contribution
         medium severity + network OK  -> escalate to cloud
         medium severity + network DOWN -> keep edge result
    5. If kept on edge, publish just the result.
       If escalated, publish the raw ECG window for the cloud Lambda to score.
    6. Network condition simulator injects latency/drops at publish time so
       routed-to-cloud traffic experiences the right "network feel".

The fallback case (step 4, third row) is what differentiates this from
Bhattarai et al. (2022). Their severity-only policy has no defined behavior
when a high-severity anomaly cannot reach the cloud; ours always produces
a result locally instead of silently dropping the alert. Across our
6,000-window evaluation, 48 windows hit this case, all handled correctly.
See paper Section 7.9 and docs/results.md for the breakdown.

Run as a script:
    python edge-component/adaptive_offloading.py \
        --pipeline hybrid --condition stable --num-windows 500
"""

import argparse
import base64
import json
import random
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import psutil
from awscrt import mqtt
from awsiot import mqtt_connection_builder

# Allow running this file directly from edge-component/ without installing the
# repo as a package — config.py lives one directory up.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import edge_inference
from network_simulator import NetworkSimulator
import config

# ============================================================
# Configuration (loaded from config.py / environment variables)
# ============================================================

# AWS IoT identity for this pipeline. The hybrid device ID is shared with
# the edge pipeline; in the original deployment they ran on the same EC2
# instance and used the same certificate.
ENDPOINT = config.IOT_ENDPOINT
CLIENT_ID = config.HYBRID_DEVICE_ID
DEVICE_ID = config.HYBRID_DEVICE_ID
CERT_DIR = config.cert_dir_for(DEVICE_ID)
TOPIC = f"{config.IOT_TOPIC_PREFIX}/{DEVICE_ID}"

EDGE_MODEL_PATH = str(config.EDGE_MODEL_PATH)
X_TEST_PATH = config.X_TEST_PATH
Y_TEST_PATH = config.Y_TEST_PATH

# Float -> int16 scale factor. Must match cloud-lambda/lambda_function.py
# or the Lambda will dequantize the samples wrong.
INT16_SCALE = config.INT16_SCALE

# Severity zone boundaries. Paper Section 7.8 justifies 0.30 as sitting on a
# natural cluster boundary in the edge model's confidence distribution
# (not arbitrary). The 0.70 upper bound is symmetric and aligned with the
# calibration analysis in Section 7.7.
LOW_SEVERITY_THRESHOLD = config.LOW_SEVERITY_THRESHOLD
HIGH_SEVERITY_THRESHOLD = config.HIGH_SEVERITY_THRESHOLD

# Network-health gates. All four must be satisfied to escalate to cloud.
# Paper Section 5.7 has the threshold justifications.
MAX_LATENCY_MS = config.MAX_LATENCY_MS
MIN_BANDWIDTH_MBPS = config.MIN_BANDWIDTH_MBPS
MAX_CPU_PERCENT = config.MAX_CPU_PERCENT

# Translation between the NetworkSimulator's internal state names (legacy
# uppercase, retained to avoid breaking the existing results) and the
# lowercase condition names used everywhere else (CLI, payload, DynamoDB,
# analysis notebook).
CONDITION_MAP = {
    "STABLE": "stable",
    "DEGRADED": "degraded",
    "HIGH_LATENCY": "contention",
    "OFFLINE": "offline",
}

# Per-condition latency ranges and drop probabilities applied at publish
# time. These mirror the values in NetworkSimulator but operate on the
# transport layer (sleep before publish, skip publish entirely on drop)
# rather than on the metrics that feed the routing decision. The two have
# to agree, which is why both live in this file's view.
NETWORK_CONDITIONS = {
    "stable":     {"latency_range_ms": (10, 49),    "drop_probability": 0.0},
    "degraded":   {"latency_range_ms": (200, 500),  "drop_probability": 0.05},
    "contention": {"latency_range_ms": (501, 1200), "drop_probability": 0.15},
    "offline":    {"latency_range_ms": (0, 0),      "drop_probability": 1.0},
}


# ============================================================
# Network condition application (transport-layer)
# ============================================================

def apply_network_delay(condition_name: str, is_cloud_routed: bool) -> bool:
    """Simulate the chosen network condition at publish time.

    Returns True if the message should be sent, False if the simulator
    decides to drop it. Drops are only applied to cloud-routed traffic
    because edge-routed traffic also reaches IoT Core (for unified
    logging), and dropping it would create an asymmetric loss pattern
    that distorts the resilience metric — the whole point of the edge
    pipeline being 100% resilient.

    When the message is not dropped, the function sleeps for a uniformly
    random duration inside the condition's latency range, which is what
    creates the per-condition end-to-end latency the paper reports.
    """
    cond = NETWORK_CONDITIONS[condition_name]
    if is_cloud_routed and random.random() < cond["drop_probability"]:
        return False
    lo, hi = cond["latency_range_ms"]
    if hi > 0:
        time.sleep(random.uniform(lo, hi) / 1000.0)
    return True


# ============================================================
# Severity classification + routing policy
# ============================================================

def compute_severity(prob_anomaly: float) -> str:
    """Bucket an edge anomaly probability into low / medium / high.

    The three zones map directly to the routing intuition:
        low    : confidently normal      -> no need for cloud second opinion
        high   : confidently anomalous   -> escalate for cloud confirmation
        medium : uncertain               -> cloud is best placed to resolve

    See paper Section 7.7 for calibration evidence that the edge model is
    reliable at the extremes (low/high) but miscalibrated in the middle,
    which is why ambiguous windows are exactly the ones worth escalating.
    """
    if prob_anomaly < LOW_SEVERITY_THRESHOLD:
        return "low"
    elif prob_anomaly > HIGH_SEVERITY_THRESHOLD:
        return "high"
    else:
        return "medium"


def route_decision(
    severity_zone: str,
    latency_ms: float,
    bandwidth_mbps: float,
    is_connected: bool,
    cpu_load: float,
    pipeline: str,
) -> tuple[str, str]:
    """Decide whether this window stays on edge or escalates to cloud.

    Returns (route, reason) where route is "edge" or "cloud" and reason
    is one of five tags used for routing-decision audits in the results
    data. The reason tag is what makes the hybrid breakdown figure
    (analysis/figures/fig5_route_reasons.png) possible.

    This is the policy that defines the project's contribution. The
    Bhattarai-equivalent policy would be just `if severity == "high":
    return "cloud"`. Our extension is the network_ok gate: a high
    severity window with no network falls back to the edge model
    instead of producing no result at all.
    """
    # Edge-only pipeline short-circuit: never look at network state, always
    # keep the result local. Sharing this function with the edge pipeline
    # means the edge baseline runs the exact same code path as hybrid
    # minus the routing branch, which makes the comparison cleaner.
    if pipeline == "edge":
        return "edge", "edge_only_pipeline"

    # The four-signal network health check. CPU is in here because a
    # saturated edge device handling the cloud round-trip is in a worse
    # state than one not under load — being responsive matters.
    network_ok = (
        is_connected
        and latency_ms < MAX_LATENCY_MS
        and bandwidth_mbps >= MIN_BANDWIDTH_MBPS
        and cpu_load < MAX_CPU_PERCENT
    )

    if severity_zone == "low":
        # Edge model is confidently normal: don't waste a cloud call.
        return "edge", "low_severity_skip_cloud"

    if severity_zone == "high":
        if network_ok:
            return "cloud", "high_severity_escalation"
        # *** The contribution. ***
        # Bhattarai et al. (2022) have no defined behavior here. Our
        # policy says: a high-severity anomaly is too important to lose.
        # If the cloud is unreachable, surface the edge model's answer
        # instead of dropping the window. See paper Section 7.9 for the
        # 48 windows this branch handled across the evaluation.
        return "edge", "high_severity_network_unavailable"

    # Medium severity. Cloud resolves ambiguity when reachable; otherwise
    # the edge answer is the best available signal.
    if network_ok:
        return "cloud", "ambiguous_escalation"
    return "edge", "ambiguous_network_unavailable"


# ============================================================
# ECG window encoding for MQTT transport
# ============================================================

def encode_window(window: np.ndarray) -> str:
    """Serialize a float ECG window to base64-encoded int16.

    int16 losslessly encodes MIT-BIH's 11-bit ADC values at a fraction of
    the size of float32 (50% smaller payload, 7.2 KB instead of 14.4 KB).
    The INT16_SCALE factor must match what the Lambda's decode step
    expects, or the cloud model will see garbage.
    """
    flat = window.flatten()
    scaled = (flat * INT16_SCALE).clip(-32768, 32767).astype(np.int16)
    return base64.b64encode(scaled.tobytes()).decode("utf-8")


# ============================================================
# MQTT connection setup
# ============================================================

def connect_mqtt() -> mqtt.Connection:
    """Open an mTLS MQTT connection to AWS IoT Core.

    Each pipeline runs as its own IoT Thing with its own X.509 certificate
    bundle living under certs/<device-id>/. The bundle is three files:
    a .pem.crt (this device's cert), a .pem.key (its private key), and
    AmazonRootCA1.pem (the root CA chain). The .crt and .key filenames
    are not standardized, so we glob for them rather than hardcoding.
    """
    cert_path = next(CERT_DIR.glob("*.pem.crt"))
    key_path = next(CERT_DIR.glob("*.pem.key"))
    ca_path = CERT_DIR / "AmazonRootCA1.pem"

    print(f"Connecting to {ENDPOINT} as {CLIENT_ID}...")
    conn = mqtt_connection_builder.mtls_from_path(
        endpoint=ENDPOINT,
        cert_filepath=str(cert_path),
        pri_key_filepath=str(key_path),
        ca_filepath=str(ca_path),
        client_id=CLIENT_ID,
        clean_session=True,
        keep_alive_secs=30,
    )
    conn.connect().result()
    print("Connected to AWS IoT Core.\n")
    return conn


# ============================================================
# Main streaming loop
# ============================================================

def stream_windows(
    pipeline: str,
    condition_name: str,
    num_windows: int,
    throttle_seconds: float,
) -> None:
    """Replay preprocessed ECG windows through the chosen pipeline.

    Runs one streaming pass over the test set: for each window, runs edge
    inference, applies the routing decision, builds a payload, and
    publishes to MQTT. Prints a one-line status per window so a human can
    watch the run in real time and spot anomalies early.
    """
    print(f"=== Adaptive Offloading ===")
    print(f"Pipeline: {pipeline} | Condition: {condition_name} | Windows: {num_windows}\n")

    # Load the preprocessed test set produced by models/preprocess_mitbih.py.
    # X is shape (N, 3600, 1) and y is shape (N,). They must be aligned —
    # window i in X is labeled by y[i].
    print(f"Loading {X_TEST_PATH}...")
    X = np.load(X_TEST_PATH)
    y = np.load(Y_TEST_PATH)
    print(f"Loaded {len(X)} windows, label balance: {np.bincount(y.astype(int))}\n")

    # Cap the requested count at what's actually available so a typo'd
    # --num-windows doesn't IndexError mid-run.
    if num_windows > len(X):
        num_windows = len(X)

    print(f"Loading edge model from {EDGE_MODEL_PATH}...")
    interpreter = edge_inference.load_model(EDGE_MODEL_PATH)
    print("Edge model loaded.\n")

    conn = connect_mqtt()

    # The simulator uses uppercase legacy names internally; flip the map to
    # translate from the lowercase CLI name back.
    net_sim = NetworkSimulator()
    internal_state = {v: k for k, v in CONDITION_MAP.items()}[condition_name]
    net_sim.set_state(internal_state)

    edge_count = 0
    cloud_count = 0
    started_at = time.time()

    for i in range(num_windows):
        window = X[i]
        true_label_str = "anomaly" if int(y[i]) == 1 else "normal"

        # window_id encodes pipeline + condition + index + short uuid so
        # rows are unique across reruns. The pipeline + condition prefix
        # also makes it trivial to filter by experiment in DynamoDB.
        window_id = f"{pipeline}-{condition_name}-{i:05d}-{uuid.uuid4().hex[:6]}"
        sent_ts = time.time()

        # --- Step 1: always run edge inference first ---
        edge_pred, edge_confidence_pct, edge_inference_ms = edge_inference.run_local_inference(
            interpreter, window
        )
        prob_anomaly = edge_confidence_pct / 100.0
        edge_prediction_str = "anomaly" if edge_pred == 1 else "normal"
        severity_zone = compute_severity(prob_anomaly)

        # --- Step 2: sample live network and host state ---
        # interval=None makes psutil return the CPU% since its previous call,
        # which is non-blocking. The first call right after import returns 0.0;
        # in a long-running loop the values stabilize within a few iterations.
        latency_ms, bandwidth_mbps, is_connected = net_sim.get_network_metrics()
        cpu_load = psutil.cpu_percent(interval=None)

        # --- Step 3: apply the routing policy ---
        route, reason = route_decision(
            severity_zone, latency_ms, bandwidth_mbps,
            is_connected, cpu_load, pipeline,
        )

        print(
            f"[{i+1}/{num_windows}] {window_id} | "
            f"severity={severity_zone} ({prob_anomaly:.2f}) | "
            f"latency={latency_ms:.0f}ms | route={route} | reason={reason}"
        )

        # --- Step 4: build the payload ---
        # Every payload carries the routing audit fields regardless of
        # which route was chosen. The unified schema is what lets the
        # analysis notebook do a single concat across pipelines.
        payload = {
            "device_id": DEVICE_ID,
            "window_id": window_id,
            "timestamp": sent_ts,
            "pipeline": pipeline,
            "network_condition": condition_name,
            "true_label": true_label_str,
            "edge_prediction": edge_prediction_str,
            "edge_confidence": round(prob_anomaly, 4),
            "severity_zone": severity_zone,
            "route_decision": route,
            "route_reason": reason,
        }

        if route == "edge":
            # Edge-routed: ship the already-computed result. The cloud
            # Lambda is the single DynamoDB writer (see paper Section 5.2
            # on Learner Lab constraints), so even edge results travel
            # through MQTT for unified logging.
            payload["prediction"] = edge_prediction_str
            payload["confidence"] = round(prob_anomaly, 4)
            payload["inference_ms"] = round(edge_inference_ms, 2)
            edge_count += 1
            print(f"    -> Edge result: {edge_prediction_str} ({prob_anomaly:.4f})")
        else:
            # Cloud-routed: ship the raw ECG samples so the Lambda's ResNet
            # can score them. This is the only path that costs bandwidth.
            payload["ecg_samples"] = encode_window(window)
            cloud_count += 1
            print(f"    -> Offloading to cloud ({len(json.dumps(payload)) / 1024:.1f} KB)")

        # --- Step 5: apply network condition at publish time ---
        # Drops only affect cloud-routed traffic (see apply_network_delay
        # docstring). Refresh the timestamp after the sleep so the Lambda
        # measures end-to-end latency from the moment of attempted send,
        # not the moment of inference start.
        is_cloud_routed = (route == "cloud")
        should_send = apply_network_delay(condition_name, is_cloud_routed)
        payload["timestamp"] = time.time()

        if should_send:
            try:
                conn.publish(
                    topic=TOPIC,
                    payload=json.dumps(payload),
                    qos=mqtt.QoS.AT_LEAST_ONCE,
                )
            except Exception as e:
                # Don't crash the whole run on a transient publish failure;
                # log and move on. Drops are recorded by their absence in
                # DynamoDB, which is what feeds the resilience metric.
                print(f"    MQTT publish failed: {e}")
        else:
            print(f"    DROPPED (simulated network drop)")

        # Optional pacing between windows. The default 0.1 s keeps the
        # broker from being hammered during a 500-window run; setting it
        # to 0 lets the loop go as fast as MQTT publishes will allow.
        if throttle_seconds > 0:
            time.sleep(throttle_seconds)

    # Brief grace period before disconnect so the last few publishes
    # finish their AT_LEAST_ONCE acks before we tear the connection down.
    time.sleep(2)
    conn.disconnect().result()

    elapsed = time.time() - started_at
    print(f"\n=== Run complete ===")
    print(f"Pipeline: {pipeline} | Condition: {condition_name}")
    print(f"Windows: {num_windows} | Edge: {edge_count} | Cloud: {cloud_count}")
    print(f"Cloud offload rate: {100*cloud_count/num_windows:.1f}%")
    print(f"Elapsed: {elapsed:.1f}s")


# ============================================================
# CLI entry point
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid/Edge adaptive offloading pipeline")
    parser.add_argument(
        "--pipeline", choices=["hybrid", "edge"], required=True,
        help="hybrid = network-aware routing; edge = always local",
    )
    parser.add_argument(
        "--condition", choices=["stable", "degraded", "contention", "offline"],
        required=True,
        help="Simulated network condition for this run",
    )
    parser.add_argument(
        "--num-windows", type=int, default=100,
        help="Number of ECG windows to stream (capped at test set size)",
    )
    parser.add_argument(
        "--throttle", type=float, default=0.1,
        help="Seconds to sleep between windows (0 = no throttling)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="RNG seed for deterministic drop/latency draws",
    )
    args = parser.parse_args()

    # Fixed seed makes a run reproducible: same drops, same latency draws.
    # Cross-condition comparisons in the paper rely on this being stable.
    np.random.seed(args.seed)
    random.seed(args.seed)

    # Pre-flight checks so a missing file fails loudly before MQTT setup
    # rather than mid-run with a less obvious error.
    if not X_TEST_PATH.exists():
        print(f"ERROR: {X_TEST_PATH} not found. Run preprocess_mitbih.py first.")
        return
    if not Y_TEST_PATH.exists():
        print(f"ERROR: {Y_TEST_PATH} not found. Run preprocess_mitbih.py first.")
        return
    if not CERT_DIR.exists():
        print(f"ERROR: {CERT_DIR} not found. Check certs directory.")
        return

    stream_windows(args.pipeline, args.condition, args.num_windows, args.throttle)


if __name__ == "__main__":
    main()
