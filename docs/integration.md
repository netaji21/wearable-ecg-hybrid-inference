# Integration Specs

## Payload format (JSON over MQTT)

All ECG windows published to `ecg/windows/{device_id}` must use this schema:

```json
{
  "device_id": "ecg-simulator-01",
  "window_id": "<unique per window>",
  "timestamp": 1713350000.0,
  "pipeline": "cloud | edge | hybrid",
  "network_condition": "stable | degraded | contention | offline",
  "ecg_samples": "<base64-encoded int16 array, 3600 samples>",
  "true_label": "normal | anomaly"
}
```

### Field notes

- `window_id` — must be unique (DynamoDB overwrites on collision). Suggestion: `{record_id}-{window_index}` or `{timestamp_ms}-{uuid_short}`
- `timestamp` — unix float, used for end-to-end latency measurement
- `pipeline` — tag so results can be filtered by architecture in analysis
- `network_condition` — injected by the simulator wrapper
- `ecg_samples` — 3600 samples = 10s × 360Hz, int16 losslessly encodes MIT-BIH's 11-bit ADC
- `true_label` — derived from MIT-BIH beat annotations at simulator-time for offline accuracy scoring

## Result schema (DynamoDB: `ecg-inference-results`)

Partition key: `device_id`
Sort key: `window_id`

Attributes written by Lambda (cloud pipeline):
- `pipeline`, `prediction`, `confidence`, `true_label`
- `network_condition`
- `inference_ms`, `e2e_ms`, `sent_ts`, `processed_ts`, `aws_ingest_ts`
- `model_version`

Edge/hybrid pipelines write to the same table with the same schema but different `pipeline` values.

## Normalization

Model input preprocessing (TBD — Amanda to fill in):
- Mean / std or min-max values used in training
- Any filtering applied

All three pipelines must use identical preprocessing for valid comparison.