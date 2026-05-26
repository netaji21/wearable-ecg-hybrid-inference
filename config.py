"""
Centralized configuration for all three pipelines.

Values come from environment variables (typically loaded from a .env file)
with safe defaults so the code stays runnable for local development. See
.env.example for the full list of supported variables.

Anything secret (certificates, private keys, AWS credentials) is loaded by
path and the files themselves are gitignored. The defaults here are all
non-secret: endpoint hostnames, device IDs, topic prefixes, thresholds.
"""

from __future__ import annotations

import os
from pathlib import Path

# Try to load a .env file at project root if python-dotenv is installed.
# Not a hard dependency: if it isn't, env vars set in the shell still work.
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass


# ---------------------------------------------------------------------------
# AWS IoT Core
# ---------------------------------------------------------------------------

# The original team's IoT endpoint, kept as a default so the code stays
# runnable out of the box for anyone reading the repo. Override with your
# own endpoint via the IOT_ENDPOINT env var.
IOT_ENDPOINT: str = os.environ.get(
    "IOT_ENDPOINT",
    "a2w9n0w0xzkzmj-ats.iot.us-east-1.amazonaws.com",
)

IOT_TOPIC_PREFIX: str = os.environ.get("IOT_TOPIC_PREFIX", "ecg/windows")

# Per-pipeline device identifiers. The original deployment used three
# separate IoT Things, one per pipeline, each with its own certificate.
CLOUD_DEVICE_ID: str = os.environ.get("CLOUD_DEVICE_ID", "ecg-simulator-01")
EDGE_DEVICE_ID: str = os.environ.get("EDGE_DEVICE_ID", "edge-netaji-02")
HYBRID_DEVICE_ID: str = os.environ.get("HYBRID_DEVICE_ID", "hybrid-netaji-01")


# ---------------------------------------------------------------------------
# Certificate paths
# ---------------------------------------------------------------------------

# Certificates are gitignored. Drop them at certs/<device-id>/ or override
# the location with CERT_ROOT.
CERT_ROOT: Path = Path(os.environ.get("CERT_ROOT", "certs"))


def cert_dir_for(device_id: str) -> Path:
    """Return the cert directory for a given device, e.g. certs/edge-netaji-02/."""
    return CERT_ROOT / device_id


# ---------------------------------------------------------------------------
# Data paths
# ---------------------------------------------------------------------------

PROCESSED_DATA_DIR: Path = Path(
    os.environ.get("PROCESSED_DATA_DIR", "edge-component/data/processed")
)
X_TEST_PATH: Path = PROCESSED_DATA_DIR / "X_test.npy"
Y_TEST_PATH: Path = PROCESSED_DATA_DIR / "y_test.npy"

EDGE_MODEL_PATH: Path = Path(
    os.environ.get("EDGE_MODEL_PATH", "edge-component/edge_model_int8.tflite")
)


# ---------------------------------------------------------------------------
# ECG encoding
# ---------------------------------------------------------------------------

# Samples per 10-second ECG window at 360 Hz.
WINDOW_SAMPLES: int = 3600

# Float -> int16 scale factor used when packing ECG samples for transport.
# Mirrors the value in cloud-lambda/lambda_function.py and must stay in sync.
INT16_SCALE: int = 8192


# ---------------------------------------------------------------------------
# Routing thresholds (hybrid pipeline)
# ---------------------------------------------------------------------------
# These are the values used in the paper. The sensitivity analysis in
# Section 7.8 justifies the 0.30 low-severity threshold as sitting on a
# natural cluster boundary in the edge model's confidence distribution.

LOW_SEVERITY_THRESHOLD: float = float(os.environ.get("LOW_SEVERITY_THRESHOLD", "0.3"))
HIGH_SEVERITY_THRESHOLD: float = float(os.environ.get("HIGH_SEVERITY_THRESHOLD", "0.7"))

MAX_LATENCY_MS: float = float(os.environ.get("MAX_LATENCY_MS", "500.0"))
MIN_BANDWIDTH_MBPS: float = float(os.environ.get("MIN_BANDWIDTH_MBPS", "1.0"))
MAX_CPU_PERCENT: float = float(os.environ.get("MAX_CPU_PERCENT", "85.0"))
