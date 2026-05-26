# Cloud Lambda — ECG Inference

AWS Lambda function (container image) that receives ECG windows via IoT Core and runs anomaly detection using a Hannun-style ResNet (~9.3M params, 83% test accuracy on MIT-BIH).

## What it does

1. Receives an MQTT message from `ecg/windows/+` (routed via IoT Rule `ecg_windows_to_cloud_lambda`)
2. Decodes int16 base64 ECG samples to float32 (data arrives already preprocessed)
3. Archives the raw payload to S3 (partitioned by pipeline / condition / date / device)
4. Runs inference using the cloud ResNet
5. Writes the result + metadata to DynamoDB (`ecg-inference-results`)

## Files

- `Dockerfile` — container image definition
- `requirements.txt` — Python dependencies (tensorflow-cpu, numpy, boto3)
- `.dockerignore` — files excluded from the image
- `lambda_function.py` — handler code
- `model/cloud_model.keras` — trained model (~35 MB, NOT committed; see deployment below)

## Deployment

Lambda is deployed as a container image via ECR. To deploy:

```bash
# 1. Build the image (first build ~5 min, subsequent ~30s)
cd cloud-lambda
docker build --platform linux/amd64 -t ecg-cloud-inference:latest .

# 2. Authenticate to ECR
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin .dkr.ecr.us-east-1.amazonaws.com

# 3. Tag for ECR
docker tag ecg-cloud-inference:latest \
  .dkr.ecr.us-east-1.amazonaws.com/ecg-cloud-inference:latest

# 4. Push
docker push .dkr.ecr.us-east-1.amazonaws.com/ecg-cloud-inference:latest

# 5. Update Lambda to use the new image
aws lambda update-function-code \
  --function-name ecg-cloud-inference \
  --image-uri .dkr.ecr.us-east-1.amazonaws.com/ecg-cloud-inference:latest \
  --region us-east-1
```

## Configuration

### Environment variables

| Key | Value | Notes |
|-----|-------|-------|
| `RESULTS_TABLE` | `ecg-inference-results` | DynamoDB table name |
| `RAW_BUCKET` | `ecg-raw-windows-498` | S3 bucket for raw archive |
| `ARCHIVE_RAW` | `true` | set `false` to skip S3 writes |
| `MODEL_PATH` | `/var/task/model/cloud_model.keras` | path inside container |
| `MODEL_VERSION` | `cloud-resnet-v1` | bump on retrain |
| `INT16_SCALE` | `8192.0` | must match simulator encoding |
| `ANOMALY_THRESHOLD` | `0.5` | classification threshold |

### Execution role

`LabRole` (Learner Lab provides this).

### Runtime config

- **Package type:** Container image
- **Memory:** 5120 MB (model needs ~1 GB during load + inference; CPU scales with memory)
- **Timeout:** 60 seconds (cold start ~10s, warm inference ~200-500ms)
- **Provisioned concurrency:** off during dev. Turn on (2) before measurement runs to eliminate cold-start variance. **Turn off after** to avoid charges.

## Test event for the Lambda console

```json
{
  "device_id": "ecg-simulator-01",
  "window_id": "test-real-0001",
  "timestamp": 1713350000.0,
  "pipeline": "cloud",
  "network_condition": "stable",
  "ecg_samples": "",
  "true_label": "normal"
}
```

To generate a valid test payload, run:

```bash
python -c "
import numpy as np, base64, json
X = np.load('../data/processed/X_test.npy')
window = X[0]  # first test window
scaled = (window * 8192).clip(-32768, 32767).astype(np.int16)
print(json.dumps({
    'device_id': 'ecg-simulator-01',
    'window_id': 'test-real-0001',
    'timestamp': 1713350000.0,
    'pipeline': 'cloud',
    'network_condition': 'stable',
    'ecg_samples': base64.b64encode(scaled.tobytes()).decode('utf-8'),
    'true_label': 'normal'
}, indent=2))
"
```

## DynamoDB schema

Partition key: `device_id`, sort key: `window_id`.

| Attribute | Notes |
|-----------|-------|
| `pipeline` | `cloud` / `edge` / `hybrid` |
| `network_condition` | `stable` / `degraded` / `contention` / `offline` |
| `prediction` | `normal` / `anomaly` / `unknown` / `error` |
| `confidence` | float as string |
| `true_label` | ground truth from MIT-BIH labels |
| `inference_ms` | model inference duration |
| `e2e_ms` | end-to-end from sender timestamp to Lambda completion |
| `sent_ts` | sender unix timestamp |
| `processed_ts` | Lambda completion timestamp |
| `aws_ingest_ts` | when IoT Core received the message (ms epoch) |
| `payload_bytes` | decoded sample bytes (bandwidth metric) |
| `model_version` | which model ran |
| `s3_key` | path to archived raw window, if archived |

## Known issues / TODOs

- [ ] When model is retrained or replaced, bump `MODEL_VERSION` env var
- [ ] Add hybrid pipeline support (handle pipeline=hybrid without breaking)
- [ ] Consider batching: currently one window per invocation; could batch for throughput