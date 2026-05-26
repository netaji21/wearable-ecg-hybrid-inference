"""
Cloud-only pipeline streaming simulator (the Nawaz & Ahmed baseline).

Replays preprocessed MIT-BIH test windows and publishes each one to AWS
IoT Core unconditionally. There is no edge step, no severity check, no
routing decision: every window's raw samples go straight to the cloud
ResNet via IoT Rule -> Lambda. This is intentionally the "naive cloud
streaming" baseline that the hybrid pipeline competes against.

Why it lives in its own file (rather than as a --pipeline=cloud option
inside adaptive_offloading.py): the cloud pipeline runs from Rafa's
machine in the original deployment, with its own IoT Thing
(ecg-simulator-01) and certificate bundle, while the edge and hybrid
pipelines run from Netaji's EC2 instance with a different Thing
(hybrid-netaji-01). Splitting the simulators by host kept the certificate
provisioning simple and let the two teammates run their experiments in
parallel without stepping on each other.

Data flow:
  X_test.npy (already preprocessed: bandpass + Z-score)
    -> scale to int16 (multiply by 8192)
    -> base64 encode
    -> publish to ecg/windows/{device_id}
    -> AWS IoT Rule routes to Lambda
    -> Lambda runs cloud model
    -> result written to DynamoDB

Usage:
  python cloud_simulator.py --condition stable --num-windows 100
  python cloud_simulator.py --condition degraded --num-windows 100
  python cloud_simulator.py --condition contention --num-windows 100
  python cloud_simulator.py --condition offline --num-windows 100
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
from awscrt import mqtt
from awsiot import mqtt_connection_builder

# ============================================================
# Configuration (loaded from config.py / environment variables)
# ============================================================

import config

ENDPOINT = config.IOT_ENDPOINT
CLIENT_ID = config.CLOUD_DEVICE_ID
DEVICE_ID = config.CLOUD_DEVICE_ID
CERT_DIR = config.cert_dir_for(DEVICE_ID)
TOPIC = f"{config.IOT_TOPIC_PREFIX}/{DEVICE_ID}"
PIPELINE = "cloud"

X_TEST_PATH = config.X_TEST_PATH
Y_TEST_PATH = config.Y_TEST_PATH

INT16_SCALE = config.INT16_SCALE

# Network condition profiles
# These are simulated by adding sleep before publish and (for offline) skipping publish
NETWORK_CONDITIONS = {
    "stable": {
        "latency_range_ms": (10, 49),
        "drop_probability": 0.0,
        "description": "Stable network: <50ms latency, full bandwidth",
    },
    "degraded": {
        "latency_range_ms": (200, 500),
        "drop_probability": 0.05,  # occasional drops
        "description": "Degraded network: 200-500ms latency, occasional drops",
    },
    "contention": {
        "latency_range_ms": (501, 1200),
        "drop_probability": 0.15,
        "description": "High contention: >500ms latency, frequent drops",
    },
    "offline": {
        "latency_range_ms": (0, 0),
        "drop_probability": 1.0,  # all messages dropped
        "description": "Offline: no connectivity",
    },
}


# ============================================================
# Network condition simulation
# ============================================================

def apply_network_delay(condition_name: str) -> bool:
    """Simulate the chosen network condition before publish.

    Returns True if the message should be sent, False if the simulator
    decides to drop it. Unlike the hybrid pipeline (which only drops
    cloud-routed traffic), the cloud-only simulator drops unconditionally
    because every window IS cloud-routed by definition.
    """
    # NOTE: local variable named `cond` (not `config`) because this file
    # imports the `config` module at the top, and using the same name
    # would shadow it for the rest of this function.
    cond = NETWORK_CONDITIONS[condition_name]

    # Decide whether to "drop" the message (simulating connection failure / timeout)
    if random.random() < cond["drop_probability"]:
        return False

    # Sleep for the simulated network latency
    lo, hi = cond["latency_range_ms"]
    if hi > 0:
        delay_ms = random.uniform(lo, hi)
        time.sleep(delay_ms / 1000.0)

    return True


# ============================================================
# Payload encoding
# ============================================================

def encode_window(window: np.ndarray) -> str:
    """
    Encode a preprocessed float32 window as base64-encoded int16 for MQTT transmission.

    The input window is already preprocessed (bandpass + Z-score) by preprocess_mitbih.py.
    This function only handles transmission encoding — multiplying by 8192 to fill the
    int16 range, casting, and base64-encoding the bytes. The Lambda inverts this with
    `samples / 8192.0`. NO bandpass or normalization happens here; that work was done
    once, offline, when X_test.npy was created.
    """
    if window.shape != (3600,) and window.shape != (3600, 1):
        raise ValueError(f"Expected window shape (3600,) or (3600, 1), got {window.shape}")

    # Flatten if 2D
    flat = window.flatten()

    # Scale to int16 range. Z-scored data is roughly [-4, 4], so * 8192 gives roughly
    # [-32768, 32767] which fills the int16 range without much clipping.
    scaled = (flat * INT16_SCALE).clip(-32768, 32767).astype(np.int16)

    # Base64-encode the raw bytes
    return base64.b64encode(scaled.tobytes()).decode("utf-8")


# ============================================================
# MQTT connection
# ============================================================

def connect_mqtt() -> mqtt.Connection:
    """Establish an MQTT connection to AWS IoT Core using device certificates."""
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
    print("Connected.")
    return conn


# ============================================================
# Main streaming loop
# ============================================================

def stream_windows(condition: str, num_windows: int, throttle_seconds: float):
    """Load test windows and stream them under the specified network condition."""
    print(f"\n=== Cloud-only simulator ===")
    print(f"Condition: {condition} ({NETWORK_CONDITIONS[condition]['description']})")
    print(f"Target windows: {num_windows}")
    print(f"Throttle between sends: {throttle_seconds}s")

    # Load preprocessed test data
    print(f"\nLoading {X_TEST_PATH}...")
    X = np.load(X_TEST_PATH)
    y = np.load(Y_TEST_PATH)
    print(f"Loaded {len(X)} windows, shape {X.shape}, label balance: {np.bincount(y)}")

    if num_windows > len(X):
        print(f"Requested {num_windows} but only {len(X)} available; using all.")
        num_windows = len(X)

    # Connect to MQTT (skip if condition is offline since nothing will send anyway,
    # but we still want to log the "attempted" rows for the resilience metric)
    conn = None
    if condition != "offline":
        try:
            conn = connect_mqtt()
        except Exception as e:
            print(f"MQTT connection failed: {e}")
            print("Continuing with all sends marked as dropped.")

    # Run sequence — sequential indices, NOT random
    sent_count = 0
    dropped_count = 0
    started_at = time.time()

    for i in range(num_windows):
        window = X[i]
        true_label_int = int(y[i])
        true_label_str = "anomaly" if true_label_int == 1 else "normal"

        window_id = f"cloud-{condition}-{i:05d}-{uuid.uuid4().hex[:6]}"

        # Build payload (per docs/integration.md)
        payload = {
            "device_id": DEVICE_ID,
            "window_id": window_id,
            "timestamp": time.time(),
            "pipeline": PIPELINE,
            "network_condition": condition,
            "ecg_samples": encode_window(window),
            "true_label": true_label_str,
        }

        # Apply network condition simulation
        should_send = apply_network_delay(condition)

        # Stamp the timestamp AFTER the simulated network delay so e2e latency is realistic
        payload["timestamp"] = time.time()

        if should_send and conn is not None:
            try:
                conn.publish(
                    topic=TOPIC,
                    payload=json.dumps(payload),
                    qos=mqtt.QoS.AT_LEAST_ONCE,
                )
                sent_count += 1
                status = "SENT"
            except Exception as e:
                dropped_count += 1
                status = f"FAILED: {e}"
        else:
            dropped_count += 1
            status = "DROPPED (simulated)"

        if (i + 1) % 10 == 0 or i == 0:
            elapsed = time.time() - started_at
            print(
                f"[{i+1}/{num_windows}] {window_id} label={true_label_str} {status} "
                f"(sent={sent_count}, dropped={dropped_count}, elapsed={elapsed:.1f}s)"
            )

        # Throttle between iterations
        if throttle_seconds > 0:
            time.sleep(throttle_seconds)

    # Disconnect cleanly
    if conn is not None:
        time.sleep(2)  # let in-flight messages finish
        conn.disconnect().result()
        print("Disconnected.")

    elapsed = time.time() - started_at
    print(f"\n=== Run complete ===")
    print(f"Condition: {condition}")
    print(f"Attempted: {num_windows}")
    print(f"Sent: {sent_count} ({100*sent_count/num_windows:.1f}%)")
    print(f"Dropped: {dropped_count} ({100*dropped_count/num_windows:.1f}%)")
    print(f"Elapsed: {elapsed:.1f}s")
    print(f"\nNote: 'Dropped' windows include both simulated-offline drops and any actual MQTT failures.")
    print(f"Resilience metric for {condition} = {100*sent_count/num_windows:.1f}%")


# ============================================================
# Entry point
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Cloud-only pipeline simulator")
    parser.add_argument(
        "--condition",
        choices=list(NETWORK_CONDITIONS.keys()),
        required=True,
        help="Network condition to simulate",
    )
    parser.add_argument(
        "--num-windows",
        type=int,
        default=100,
        help="Number of windows to stream (default 100)",
    )
    parser.add_argument(
        "--throttle",
        type=float,
        default=0.1,
        help="Seconds to sleep between window sends (default 0.1; use 10.0 for realtime)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default 42)",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    if not X_TEST_PATH.exists():
        print(f"ERROR: {X_TEST_PATH} not found. Run preprocess_mitbih.py first.")
        sys.exit(1)

    if not CERT_DIR.exists():
        print(f"ERROR: {CERT_DIR} not found. Run scripts/provision_cert.sh first.")
        sys.exit(1)

    stream_windows(args.condition, args.num_windows, args.throttle)


if __name__ == "__main__":
    main()