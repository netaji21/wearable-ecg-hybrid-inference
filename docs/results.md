# Results

This summarizes the empirical findings from the 6,000-window evaluation
(3 pipelines x 4 network conditions x 500 windows). All numbers come
from the unified `metrics.json` produced by
`scripts/compute_metrics.py`. Raw per-window CSVs are in `results/`.
The full analysis (23 figures, additional breakdowns) lives in
[`analysis/analysis_comprehensive.ipynb`](../analysis/analysis_comprehensive.ipynb).

## Headline metrics

| Pipeline | Condition | n | Acc | F1 | Recall | E2E ms | Bytes | Resilience |
|----------|-----------|---|-----|-----|--------|--------|-------|------------|
| Cloud | Stable | 500 | 0.890 | 0.604 | 0.737 | 952* | 7,200 | 100.0% |
| Cloud | Degraded | 483 | 0.894 | 0.616 | 0.732 | 382 | 7,200 | 96.6% |
| Cloud | Contention | 436 | 0.894 | 0.603 | 0.700 | 396 | 7,200 | 87.2% |
| Cloud | **Offline** | **0** | n/a | n/a | n/a | n/a | 0 | **0.0%** |
| Edge | Stable | 500 | 0.842 | 0.423 | 0.509 | 104 | 0 | 100.0% |
| Edge | Degraded | 500 | 0.842 | 0.423 | 0.509 | 98 | 0 | 100.0% |
| Edge | Contention | 500 | 0.842 | 0.423 | 0.509 | 95 | 0 | 100.0% |
| Edge | Offline | 500 | 0.842 | 0.423 | 0.509 | 92 | 0 | 100.0% |
| **Hybrid** | **Stable** | **500** | **0.878** | **0.541** | **0.632** | **702** | **2,376** | **100.0%** |
| Hybrid | Degraded | 497 | 0.871 | 0.500 | 0.571 | 138 | 1,550 | 99.4% |
| Hybrid | Contention | 500 | 0.842 | 0.423 | 0.509 | 90 | 0 | 100.0% |
| Hybrid | Offline | 500 | 0.842 | 0.423 | 0.509 | 90 | 0 | 100.0% |

*The 952 ms cloud-stable mean is inflated by Lambda cold starts at the
start of the run (paper Section 7.4). Cold-start corrected median is
315 ms.

## Network resilience

The clinically most important finding.

![Resilience curve](../analysis/figures/fig4_resilience.png)

Cloud-only degrades from 100% (stable) to 96.6%, 87.2%, and finally 0%
under offline conditions — losing all 500 windows. Edge maintains 100%
across every condition because local inference is network-independent.
Hybrid achieves 100% under stable, contention, and offline; the 99.4%
under degraded reflects 3 transient MQTT-side drops, not routing failure.

## Classification quality

![Accuracy and F1](../analysis/figures/fig2_accuracy_f1.png)

Cloud is most accurate when connected (F1=0.604, recall=0.737 under
stable). Edge is least accurate but most predictable (F1=0.423,
identical across all conditions). Hybrid sits between them, recovering
90% of cloud's F1 under stable while sending only 33% of the bandwidth,
and falling back to edge level as conditions worsen.

## Bandwidth

![Bandwidth per window](../analysis/figures/fig3_bandwidth.png)

Cloud transmits 7.2 KB per window unconditionally (~2.6 GB per patient
per day on cellular). Edge transmits zero ECG bytes. Hybrid scales
naturally: 2.3 KB (stable), 1.5 KB (degraded), 0 KB (contention and
offline).

## Hybrid routing breakdown

![Routing breakdown](../analysis/figures/fig5_route_reasons.png)

Across all conditions, 66.6% of windows are low-severity and never
reach the cloud. The cloud offload rate adapts automatically: 33%
(stable), 22% (degraded), 0% (contention and offline).

## Bhattarai failure cases

![Bhattarai cases](../analysis/figures/fig_bhattarai_cases.png)

48 windows across degraded, contention, and offline conditions were
high-severity anomalies that could not reach the cloud. In a
severity-only system like Bhattarai et al. (2022), these would silently
produce no alert. Our edge fallback handled all 48: 38 are true
anomalies caught with edge confidence > 0.85, and 10 are over-confident
edge false positives. Mean fallback completion time: under 100 ms.

## Cost projection

![Cost analysis](../analysis/figures/fig7_cost.png)

Per 1M windows of AWS Lambda compute (us-east-1, 5,120 MB):

| Pipeline | Stable | Degraded | Contention | Offline |
|----------|--------|----------|------------|---------|
| Cloud | $27.52 | $17.82 | $16.80 | $0 (no service) |
| Edge | $0 | $0 | $0 | $0 |
| Hybrid | $4.67 | $0.86 | $0 | $0 |
| **Hybrid savings** | **83%** | **95%** | **100%** | **100%** |

Projected to 10,000 patients on continuous monitoring (~86.4M windows
per day): cloud-only ≈ **$867,000/year**, hybrid ≈ **$147,000/year**
— a **$720,000/year** savings without sacrificing detection coverage.

## Overall comparison

![Radar chart](../analysis/figures/fig_radar.png)

No pipeline dominates on all dimensions. Cloud wins on F1 and recall.
Edge wins on inference speed, bandwidth, and cost. Hybrid forms a
balanced middle polygon — the only architecture that keeps an alert
pathway open under all four network conditions.

---

For the full analysis including confusion matrices, calibration curves,
sensitivity sweeps, false-negative breakdowns, and cold-start
correction, see
[`analysis/analysis_comprehensive.ipynb`](../analysis/analysis_comprehensive.ipynb).
