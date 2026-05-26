# Setup and AWS Resources

This document describes the AWS infrastructure used by the three pipelines
and how to set up a local development environment.

## AWS Environment

The original deployment ran inside a single AWS Academy Learner Lab
(Voclabs) account in `us-east-1`. The architecture is account-agnostic and
will work in any standard AWS account that supports IoT Core, Lambda
container images, and DynamoDB. The Learner Lab introduced several
constraints (no custom IAM roles, no provisioned Lambda concurrency, no
SageMaker, no Greengrass) which shaped the implementation — see paper
Section 5.2 for details.

## AWS resources

| Resource | Type | Notes |
|----------|------|-------|
| IoT Data Endpoint | IoT Core | Set as `IOT_ENDPOINT` in your `.env` file |
| `ecg-inference-results` | DynamoDB | Partition: `device_id`, Sort: `window_id`, on-demand capacity |
| `ecg-cloud-inference` | Lambda | Python 3.12, container image (TensorFlow exceeds 250 MB zip limit), 5120 MB / 60 s |
| `ecg_windows_to_cloud_lambda` | IoT Rule | `SELECT *, topic() AS topic, timestamp() AS aws_ingest_ts FROM 'ecg/windows/+'` |
| `ecg-raw-windows-498` | S3 (optional) | Raw archival of cloud-routed windows |

## IoT Things and certificates

The original deployment provisioned three IoT Things, one per pipeline:

| Device ID | Pipeline | Owner |
|-----------|----------|-------|
| `ecg-simulator-01` | Cloud-only | Rafa |
| `edge-amanda-01` | Edge-only | Amanda |
| `hybrid-netaji-01` | Hybrid adaptive | Netaji |

All three Things are attached to a shared IoT Policy
(`ecg-team-device-policy`) that grants publish-only access to
`ecg/windows/{device_id}`. Devices cannot subscribe to other topics or
access DynamoDB directly. mTLS auth is via per-device X.509 certificates,
which live under `certs/<device-id>/` locally and are gitignored.

To provision your own certificates, see `scripts/provision_cert.sh`.

## Local development setup

```bash
# 1. Clone and enter the repo
git clone https://github.com/netaji21/wearable-ecg-hybrid-inference.git
cd wearable-ecg-hybrid-inference

# 2. Create a virtual environment
python3 -m venv venv
source venv/bin/activate     # Windows: venv\Scripts\activate

# 3. Install dependencies
make setup                    # or: pip install -r requirements.txt

# 4. Configure your environment
cp .env.example .env
# Edit .env: set IOT_ENDPOINT and device IDs to match your AWS resources

# 5. Place your certificates under certs/
#    Expected layout: certs/<device-id>/{*.pem.crt, *.pem.key, AmazonRootCA1.pem}

# 6. Preprocess MIT-BIH
make preprocess
```

You can now run any of the three pipelines:

```bash
# Cloud-only baseline
python cloud_simulator.py --condition stable --num-windows 500

# Edge-only baseline
python edge-component/adaptive_offloading.py --pipeline edge --condition stable --num-windows 500

# Hybrid adaptive
python edge-component/adaptive_offloading.py --pipeline hybrid --condition stable --num-windows 500
```

## Reproducing the full evaluation

```bash
make experiment       # runs 3 pipelines x 4 conditions x 500 windows = 6,000 runs
make metrics          # rebuilds results/metrics.json
make dashboard        # launches the Streamlit results dashboard
```

If running on Learner Lab, refresh credentials at the start of each
session before invoking AWS CLI or `boto3`.
