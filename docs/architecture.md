# Architecture

This document describes the three pipelines, the AWS data flow, and the
network-aware routing policy that is the project's primary contribution.
For empirical results, see [results.md](results.md). For setup and AWS
resources, see [setup.md](setup.md).

## High-level data flow

![Pipeline diagram](../analysis/figures/fig_pipeline_diagram.png)

Each ECG window flows through one of three pipelines depending on the
experiment configuration. All three share a single AWS backend
(IoT Core → Lambda → DynamoDB), which keeps the comparison
apples-to-apples and avoids per-pipeline plumbing differences.

## The three pipelines

### 1. Cloud-only (Rafa)

```
[Simulator] --MQTT--> [IoT Core] --IoT Rule--> [Lambda: ResNet] --> [DynamoDB]
```

The cloud simulator replays preprocessed MIT-BIH windows over MQTT
(QoS=AT_LEAST_ONCE). Each window is base64-encoded as int16 (3,600
samples). An IoT Rule routes every matching message to a Lambda
function that runs a Hannun-style 34-layer 1D ResNet (~9.3M parameters)
and writes a result row to DynamoDB.

The Lambda is deployed as a container image via Amazon ECR because the
TensorFlow runtime exceeds Lambda's 250 MB zip-package limit. It is
configured with 5,120 MB memory and a 60-second timeout to accommodate
model load and warm inference.

This pipeline is our reproduction of Nawaz and Ahmed (2022) and serves
as the high-accuracy, high-latency baseline.

### 2. Edge-only (Netaji + Amanda)

```
[Simulator] --> [TFLite INT8 inference (local)] --MQTT--> [IoT Core] --> [Lambda: passthrough] --> [DynamoDB]
```

Edge inference runs entirely on the local device using an INT8-quantized
TensorFlow Lite model (~840x faster than the cloud ResNet). The result
is published to MQTT only for unified logging — Lambda just stores the
already-computed result. This pipeline is our network-independent
baseline inspired by Farag and Morsy (2023).

### 3. Hybrid adaptive (Netaji) — the contribution

```
[Simulator]
   |
   v
[Edge model (always)] --> [Severity zone] -----> [Routing decision]
                                                       |
                                          +------------+------------+
                                          v                         v
                                  [Stay on edge]            [Escalate to cloud]
                                                                    |
                                                                    v
                                                       [IoT Core --> Lambda (ResNet)]
                                                                    |
                                                                    v
                                                                [DynamoDB]
```

The hybrid pipeline always runs the edge model first to extract a
confidence score, classifies the window into a severity zone, samples
live network state, and then routes the window to either the edge result
or the cloud model. This network-aware policy extends Bhattarai et al.
(2022) by adding latency, bandwidth, and CPU load to the severity-only
decision.

## The routing policy

The decision function lives in
[`edge-component/adaptive_offloading.py`](../edge-component/adaptive_offloading.py)
as `route_decision()`. Pseudocode:

```
severity_zone = compute_severity(edge_confidence):
    low    if edge_confidence < 0.30
    high   if edge_confidence > 0.70
    medium otherwise

network_ok = is_connected
         and latency_ms < 500
         and bandwidth_mbps >= 1.0
         and cpu_load < 85%

if severity == low:           -> edge   (skip cloud, signal looks normal)
if severity == high:
    if network_ok:            -> cloud  (escalate for confirmation)
    else:                     -> edge   (FALLBACK: paper Section 5.6)
if severity == medium:
    if network_ok:            -> cloud  (cloud resolves ambiguity)
    else:                     -> edge   (best available answer)
```

The `high_severity_network_unavailable` branch is the project's primary
contribution over Bhattarai et al. Their severity-only system has no
defined behavior when a high-severity anomaly cannot reach the cloud;
ours falls back to the edge model. Across our 6,000-window evaluation,
48 such windows occurred, all handled correctly. See
[Bhattarai failure cases](results.md#bhattarai-failure-cases) for the
detailed breakdown.

## Threshold justification

| Threshold | Value | Rationale |
|-----------|-------|-----------|
| Low-severity confidence | 0.30 | Sits on a natural cluster boundary in the edge model's confidence distribution (paper Section 7.8) |
| High-severity confidence | 0.70 | Symmetric upper bound; matches calibration analysis (paper Section 7.7) |
| Max latency | 500 ms | At 500 ms net + ~300 ms Lambda + 0.4 ms edge ≈ 800 ms end-to-end, within the 1-2 s clinical target for arrhythmia alerts |
| Min bandwidth | 1 Mbps | ~173x safety factor over the 5.76 Kbps sustained requirement |
| Max CPU load | 85% | 15% headroom reserve, consistent with embedded-systems practice |

## Unified DynamoDB schema

All three pipelines write to the same table (`ecg-inference-results`)
with the same field shape. Pipelines that do not produce a particular
field write the literal string `"none"`. This makes downstream analysis
a single Pandas concat across all 6,000 rows.

Key attributes:

| Attribute | Notes |
|-----------|-------|
| `pipeline` | `cloud`, `edge`, or `hybrid` |
| `network_condition` | `stable`, `degraded`, `contention`, or `offline` |
| `prediction`, `confidence`, `true_label` | Final result and ground truth |
| `edge_prediction`, `edge_confidence` | Edge model output (hybrid only) |
| `severity_zone`, `route_decision`, `route_reason` | Hybrid routing audit fields |
| `inference_ms`, `e2e_ms` | Inference and end-to-end timing |
| `payload_bytes` | Bandwidth per window |

See [integration.md](integration.md) for the full payload schema.
