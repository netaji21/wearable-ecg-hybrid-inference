# Wearable ECG Hybrid Inference

**Network-aware adaptive task offloading for ECG anomaly detection on wearable healthcare devices.**

![Resilience comparison](analysis/figures/fig4_resilience.png)

> A cloud-only ECG monitor stops working the moment the network does.
> An edge-only monitor is reliable but less accurate. Neither is acceptable
> for a patient who experiences a cardiac event in a place with poor signal.
> This project builds and evaluates a hybrid system that adapts per-window
> to live network conditions — preserving **100% detection coverage across
> all network states** while recovering most of the cloud model's accuracy
> when connectivity allows.

---

## TL;DR

We deployed three ECG inference architectures on a unified AWS backend
(IoT Core → Lambda → DynamoDB) and evaluated them on the MIT-BIH
Arrhythmia Database across four simulated network conditions:

| | Cloud-only | Edge-only | **Hybrid (ours)** |
|---|---|---|---|
| F1 (best) | 0.604 | 0.423 | **0.541** |
| Resilience under offline | **0%** (500/500 lost) | 100% | **100%** |
| Bandwidth per window | 7.2 KB | 0 | **2.3 KB** |
| Lambda cost (per 1M windows, stable) | $27.52 | $0 | **$4.67** |
| Handles high-severity anomalies offline | No | Yes | **Yes** |

**The headline finding:** for safety-critical wearable healthcare,
*network-aware routing matters more than raw model accuracy*. Projected
to a 10,000-patient deployment, the hybrid pipeline cuts AWS Lambda
costs by **~$720,000/year** versus cloud-only while preserving full
detection coverage.

This work extends [Bhattarai et al. (2022)](https://ieeexplore.ieee.org/document/9789046)'s
severity-driven offloading by adding live network state (latency,
bandwidth, CPU load) as decision variables. Across the 6,000-window
evaluation, **48 high-severity windows occurred under degraded /
contention / offline conditions — all caught by our edge fallback**,
where Bhattarai's system would have produced no alert.

---

## Repo at a glance

```
.
├── cloud_simulator.py              # Cloud-only pipeline (publishes MQTT to AWS)
├── edge-component/
│   ├── adaptive_offloading.py      # Hybrid + edge pipelines & routing policy
│   ├── edge_inference.py           # TFLite INT8 inference wrapper
│   └── network_simulator.py        # Simulated network conditions
├── cloud-lambda/
│   ├── lambda_function.py          # Cloud ResNet inference (container Lambda)
│   └── Dockerfile                  # ECR-deployable image
├── models/
│   ├── preprocess_mitbih.py        # MIT-BIH preprocessing (bandpass + Z-score + windowing)
│   ├── edge/train_edge_model.py    # Lightweight 1D CNN + INT8 TFLite export
│   └── cloud/train_cloud_model.py  # Hannun-style 34-layer ResNet
├── scripts/compute_metrics.py      # Pulls DynamoDB results -> metrics.json
├── analysis/                       # Notebook + 23 figures
├── results/                        # Empirical CSVs (6,000 windows)
├── dashboard.py                    # Streamlit results dashboard
└── docs/
    ├── setup.md                    # AWS setup + local install
    ├── architecture.md             # Pipelines, routing policy, data flow
    ├── results.md                  # Headline metrics with figures
    └── integration.md              # MQTT payload + DynamoDB schema
```

---

## Quick start

```bash
git clone https://github.com/netaji21/wearable-ecg-hybrid-inference.git
cd wearable-ecg-hybrid-inference

# Install
make setup

# Configure
cp .env.example .env       # then edit with your IoT endpoint + device IDs

# Place mTLS certificates under certs/<device-id>/
# (gitignored; provision with scripts/provision_cert.sh)

# Run the hybrid pipeline under stable network
python edge-component/adaptive_offloading.py \
    --pipeline hybrid --condition stable --num-windows 500

# Explore the results dashboard
make dashboard
```

See [docs/setup.md](docs/setup.md) for the full AWS setup and
reproduction guide.

---

## The hybrid decision policy

The contribution of this work is a routing policy that combines edge
model confidence with live network state to pick where each ECG window
is processed. From
[`edge-component/adaptive_offloading.py`](edge-component/adaptive_offloading.py):

```python
def route_decision(severity_zone, latency_ms, bandwidth_mbps,
                   is_connected, cpu_load, pipeline):
    network_ok = (is_connected
                  and latency_ms < MAX_LATENCY_MS
                  and bandwidth_mbps >= MIN_BANDWIDTH_MBPS
                  and cpu_load < MAX_CPU_PERCENT)

    if severity_zone == "low":                          # confident normal
        return "edge", "low_severity_skip_cloud"
    if severity_zone == "high":
        if network_ok:
            return "cloud", "high_severity_escalation"
        return "edge", "high_severity_network_unavailable"   # the contribution
    # medium
    if network_ok:
        return "cloud", "ambiguous_escalation"
    return "edge", "ambiguous_network_unavailable"
```

The `high_severity_network_unavailable` branch is what differentiates
this from prior severity-only work. See
[docs/architecture.md](docs/architecture.md) for the design rationale and
threshold justifications, and
[docs/results.md](docs/results.md) for the empirical breakdown.

---

## Results

The full empirical analysis is in
[docs/results.md](docs/results.md). Headline figures:

| Behavior | Visualization |
|---|---|
| Hybrid is the only pipeline that stays at 100% across all network conditions | [resilience](analysis/figures/fig4_resilience.png) |
| Hybrid recovers 90% of cloud's F1 while transmitting 33% of the bytes | [accuracy/F1](analysis/figures/fig2_accuracy_f1.png) |
| Bandwidth adapts automatically: 2.3 KB stable → 0 KB offline | [bandwidth](analysis/figures/fig3_bandwidth.png) |
| 48 Bhattarai failure cases caught by edge fallback | [Bhattarai cases](analysis/figures/fig_bhattarai_cases.png) |
| Lambda compute cost: 83-100% savings vs. cloud-only | [cost](analysis/figures/fig7_cost.png) |

---

## Contributors

This project was built by three students at Lehigh University as the
final project for CSE 398 / 498 (Spring 2026):

- **[Netaji Meka](https://github.com/netaji21)** — Edge component, hybrid adaptive pipeline, network-aware decision engine
- **[Amanda Fogel](https://github.com/asf327)** — Machine learning models (cloud ResNet, edge CNN, TFLite export)
- **[Rafa Mantoan Borges](https://github.com/rfmantoan)** — Cloud pipeline (AWS IoT Core, Lambda, DynamoDB, IoT Rules)

This repository is a refined copy of the team's original project,
published here with permission. The empirical results, model artifacts,
and analysis are unchanged from the version reported in the paper.
See [CONTRIBUTORS.md](CONTRIBUTORS.md) for the full ownership breakdown.

---

## References

This project builds directly on three pieces of prior work:

1. **Bhattarai, A. et al.** (2022). _Adaptive Partition of ECG Diagnosis Between Cloud and Wearable Sensor Net Using Open-Loop and Closed-Loop Switch Mode._ IEEE Access, 10. (Primary baseline — we extend their severity-driven offloading with network awareness.)
2. **Nawaz, M. and Ahmed, S.** (2022). _Cloud-based Healthcare Framework for Real-time Anomaly Detection and Classification of 1-D ECG Signals._ PLOS ONE. (Cloud-only architectural reference.)
3. **Farag, M. and Morsy, M.** (2023). _A Tiny Matched Filter-Based CNN for Inter-Patient ECG Classification and Arrhythmia Detection at the Edge._ Sensors. (Edge-only architectural reference.)

Dataset: **MIT-BIH Arrhythmia Database** (Moody and Mark, 2001) via PhysioNet.

For the full reference list, see the project report.

---

## License

MIT — see [LICENSE](LICENSE).

If you use or reference this work, please cite using
[CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button
will pick it up automatically).
