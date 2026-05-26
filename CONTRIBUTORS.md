# Contributors

This project was built by three students at Lehigh University as the
final project for CSE 398 / 498 (Spring 2026).

## Team

| Name | Role | GitHub |
|------|------|--------|
| **Netaji Meka** | Edge component, hybrid adaptive pipeline, network-aware decision engine | [@netaji21](https://github.com/netaji21) |
| **Amanda Fogel** | Machine learning models (Hannun-style cloud ResNet, edge CNN, TFLite export) | [@asf327](https://github.com/asf327) |
| **Rafa Mantoan Borges** | Cloud pipeline (AWS IoT Core, Lambda, DynamoDB, IoT Rules, mTLS auth) | [@rfmantoan](https://github.com/rfmantoan) |

## Component ownership

This table mirrors the implementation ownership documented in the original
project report. Anyone reading the code can use it to map a file or
directory back to its primary author.

| Area | Primary author | Files |
|------|----------------|-------|
| Cloud pipeline simulator | Rafa | `cloud_simulator.py` |
| Cloud inference Lambda | Rafa | `cloud-lambda/lambda_function.py`, `cloud-lambda/Dockerfile` |
| AWS IoT setup, certificate provisioning | Rafa | `scripts/provision_cert.sh`, integration docs |
| Edge TFLite inference module | Netaji | `edge-component/edge_inference.py` |
| Adaptive offloading pipeline | Netaji | `edge-component/adaptive_offloading.py` |
| Network condition simulator | Netaji | `edge-component/network_simulator.py` |
| Hybrid routing decision policy | Netaji | `edge-component/adaptive_offloading.py` (`route_decision`) |
| Edge model architecture and training | Amanda | `models/edge/train_edge_model.py` |
| Cloud model architecture and training | Amanda | `models/cloud/train_cloud_model.py`, `models/cloud/evaluate_cloud_model.py` |
| MIT-BIH preprocessing | Amanda | `models/preprocess_mitbih.py` |
| Experiment orchestration | Joint | `run_experiments.py` |
| Metrics computation and analysis | Joint | `scripts/compute_metrics.py`, `analysis/analysis_comprehensive.ipynb` |
| Streamlit results dashboard | Joint | `dashboard.py` |

## How this repository relates to the original

The original team repository was hosted on Rafa's GitHub during the
course. This copy is published with permission from Amanda and Rafa as
part of Netaji's project portfolio, with minor refinements (config layer,
restructuring, expanded documentation) on top of the same working code.
All empirical results in `results/` and `analysis/` are unchanged from
the original 6,000-window evaluation reported in the paper.
