"""
ECG cloud inference Lambda — production version with real model.

Receives an ECG window via MQTT -> IoT Rule, decodes it, runs inference
using the trained Hannun-style ResNet, and writes the result to DynamoDB.

Handles three pipeline types:
  - pipeline=cloud: run cloud model inference on ecg_samples
  - pipeline=edge: edge result already computed, just store it
  - pipeline=hybrid, route_decision=cloud: run cloud model, store severity fields too
  - pipeline=hybrid, route_decision=edge: edge result already computed, store with severity fields

Expected event schema (per docs/integration.md):
{
  "device_id": str,
  "window_id": str,
  "timestamp": float,
  "pipeline": "cloud" | "edge" | "hybrid",
  "network_condition": "stable" | "degraded" | "contention" | "offline",
  "ecg_samples": str,         # base64-encoded int16, 3600 samples (cloud/hybrid-cloud only)
  "true_label": "normal" | "anomaly",

  # Severity fields (hybrid pipeline only)
  "edge_prediction": str,     # "normal" | "anomaly"
  "edge_confidence": float,   # edge model prob_anomaly in [0, 1]
  "severity_zone": str,       # "low" | "medium" | "high"
  "route_decision": str,      # "edge" | "cloud"
  "route_reason": str,        # e.g. "low_severity_skip_cloud"

  # Edge pipeline only (pre-computed result)
  "prediction": str,          # "normal" | "anomaly"
  "confidence": float,
  "inference_ms": float,
  "e2e_ms": float,
}

Plus fields injected by the IoT Rule:
  "topic": "ecg/windows/<device_id>"
  "aws_ingest_ts": int
"""

import base64
import json
import logging
import os
import time
from datetime import datetime, timezone

import boto3
import numpy as np
from botocore.exceptions import ClientError
import tensorflow as tf

# ---- Config (env vars with defaults) ----
RESULTS_TABLE = os.environ.get("RESULTS_TABLE", "ecg-inference-results")
RAW_BUCKET = os.environ.get("RAW_BUCKET", "ecg-raw-windows-498")
ARCHIVE_RAW = os.environ.get("ARCHIVE_RAW", "false").lower() == "true"
MODEL_PATH = os.environ.get("MODEL_PATH", "/var/task/model/cloud_model.keras")
MODEL_VERSION = os.environ.get("MODEL_VERSION", "cloud-resnet-v1")
EXPECTED_SAMPLES = 3600
INT16_SCALE = float(os.environ.get("INT16_SCALE", "8192.0"))
ANOMALY_THRESHOLD = float(os.environ.get("ANOMALY_THRESHOLD", "0.5"))

# ---- Clients ----
dynamodb = boto3.resource("dynamodb")
table = dynamodb.Table(RESULTS_TABLE)
s3 = boto3.client("s3")

logger = logging.getLogger()
logger.setLevel(logging.INFO)

# ---- Model loading (lazy) ----
_MODEL = None

def get_model():
    global _MODEL
    if _MODEL is None:
        logger.info(f"Cold start: loading model from {MODEL_PATH}")
        t0 = time.time()
        _MODEL = tf.keras.models.load_model(MODEL_PATH, compile=False)
        _ = _MODEL(np.zeros((1, EXPECTED_SAMPLES, 1), dtype=np.float32), training=False).numpy()
        logger.info(
            f"Model loaded and warmed up in {(time.time()-t0)*1000:.0f}ms. "
            f"Params: {_MODEL.count_params():,}"
        )
    return _MODEL


def decode_samples(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    arr_int16 = np.frombuffer(raw, dtype=np.int16)
    return arr_int16.astype(np.float32) / INT16_SCALE


def run_inference(samples: np.ndarray) -> tuple[str, float]:
    x = samples.reshape(1, -1, 1).astype(np.float32)
    prob_anomaly = float(get_model()(x, training=False).numpy()[0, 0])
    if prob_anomaly >= ANOMALY_THRESHOLD:
        return "anomaly", prob_anomaly
    else:
        return "normal", 1.0 - prob_anomaly


def archive_to_s3(event: dict, device_id: str, window_id: str,
                   pipeline: str, condition: str) -> str:
    if not ARCHIVE_RAW or not RAW_BUCKET:
        return "none"

    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    safe_window_id = window_id.replace("/", "_")
    key = (
        f"pipeline={pipeline}/"
        f"condition={condition}/"
        f"date={date_str}/"
        f"device={device_id}/"
        f"{safe_window_id}.json"
    )

    try:
        s3.put_object(
            Bucket=RAW_BUCKET,
            Key=key,
            Body=json.dumps(event).encode("utf-8"),
            ContentType="application/json",
        )
        return key
    except ClientError as e:
        logger.warning(f"S3 archive failed for {window_id}: {e}")
        return "none"


def lambda_handler(event, context):
    t_start = time.time()

    # ---- Extract common fields ----
    device_id = event.get("device_id", "unknown")
    window_id = event.get("window_id", f"win-{int(t_start*1000)}")
    sent_ts = float(event.get("timestamp", t_start))
    pipeline = event.get("pipeline", "cloud")
    condition = event.get("network_condition", "unknown")
    true_label = event.get("true_label", "unknown")
    aws_ingest_ts = str(event.get("aws_ingest_ts", "none"))
    route_decision = event.get("route_decision", "none")

    # ---- Extract severity fields (hybrid only, "none" for cloud and edge) ----
    edge_prediction = str(event.get("edge_prediction", "none"))
    edge_confidence = event.get("edge_confidence", None)
    severity_zone = str(event.get("severity_zone", "none"))
    route_reason = str(event.get("route_reason", "none"))

    # ---- Determine whether cloud inference is needed ----
    needs_cloud_inference = (
        pipeline == "cloud"
        or (pipeline == "hybrid" and route_decision == "cloud")
    )

    # ---- Run inference or pass through edge result ----
    t_inf_start = time.time()
    samples_bytes = 0
    s3_key = "none"

    if needs_cloud_inference:
        encoded = event.get("ecg_samples")
        samples = None

        if encoded:
            try:
                samples = decode_samples(encoded)
                samples_bytes = len(base64.b64decode(encoded))
                if samples.shape[0] != EXPECTED_SAMPLES:
                    logger.warning(
                        f"{window_id}: expected {EXPECTED_SAMPLES} samples, "
                        f"got {samples.shape[0]}"
                    )
                    samples = None
            except Exception as e:
                logger.error(f"{window_id}: failed to decode samples: {e}")
                samples = None

        s3_key = archive_to_s3(event, device_id, window_id, pipeline, condition)

        if samples is not None:
            try:
                cloud_prediction, cloud_confidence = run_inference(samples)
            except Exception as e:
                logger.error(f"{window_id}: inference failed: {e}")
                cloud_prediction, cloud_confidence = "error", 0.0
        else:
            cloud_prediction, cloud_confidence = "unknown", 0.0

        final_prediction = cloud_prediction
        final_confidence = cloud_confidence
        inference_ms = round((time.time() - t_inf_start) * 1000, 2)

    else:
        # Edge result already computed — pass through
        cloud_prediction = "none"
        cloud_confidence = None
        final_prediction = event.get("prediction", "unknown")
        final_confidence = float(event.get("confidence", 0.0))
        inference_ms = float(event.get("inference_ms", 0.0))

    t_inf_end = time.time()
    e2e_ms = round((t_inf_end - sent_ts) * 1000, 2)

    # ---- Build DynamoDB item — all fields always present ----
    item = {
        # Keys
        "device_id":            device_id,
        "window_id":            window_id,

        # Pipeline metadata
        "pipeline":             pipeline,
        "network_condition":    condition,
        "true_label":           true_label,
        "model_version":        MODEL_VERSION,

        # Final result
        "final_prediction":     final_prediction,
        "prediction":           final_prediction,   # backwards compat alias
        "confidence":           str(round(final_confidence, 4)),

        # Cloud inference fields ("none" when edge-routed)
        "cloud_prediction":     str(cloud_prediction),
        "cloud_confidence":     str(round(float(cloud_confidence), 4)) if cloud_confidence is not None else "none",

        # Severity / routing fields ("none" for cloud and edge pipelines)
        "edge_prediction":      edge_prediction,
        "edge_confidence":      str(round(float(edge_confidence), 4)) if edge_confidence is not None else "none",
        "severity_zone":        severity_zone,
        "route_decision":       str(route_decision),
        "route_reason":         route_reason,

        # Latency
        "inference_ms":         str(inference_ms),
        "e2e_ms":               str(e2e_ms),

        # Timestamps
        "sent_ts":              str(sent_ts),
        "processed_ts":         str(t_inf_end),
        "aws_ingest_ts":        aws_ingest_ts,

        # Bandwidth
        "payload_bytes":        str(samples_bytes),

        # S3
        "s3_key":               s3_key,
    }

    # ---- Write to DynamoDB ----
    try:
        table.put_item(Item=item)
    except ClientError as e:
        logger.error(f"DynamoDB write failed for {window_id}: {e}")
        raise

    logger.info(
        f"{device_id}/{window_id} pipeline={pipeline} condition={condition} "
        f"route={route_decision} severity={severity_zone} "
        f"-> {final_prediction} ({final_confidence:.4f}), "
        f"inference={inference_ms}ms, e2e={e2e_ms}ms"
    )

    return {"statusCode": 200, "body": json.dumps(item)}