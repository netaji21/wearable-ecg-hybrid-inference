"""
compute_metrics.py — Query DynamoDB and compute all paper metrics.

Pulls all results from ecg-inference-results and computes:
  - Accuracy, F1, precision, recall per pipeline x condition
  - Mean/median latency (inference_ms, e2e_ms) per pipeline x condition
  - Bandwidth (payload_bytes) per pipeline x condition
  - Network resilience (% windows successfully processed) per pipeline x condition
  - Route reason breakdown (hybrid only)
  - Severity zone distribution (hybrid only)

Outputs:
  - results/metrics.json   — full metrics dict
  - results/metrics.csv    — flat table for quick inspection

Usage:
  python compute_metrics.py
  python compute_metrics.py --device-ids ecg-simulator-01 edge-netaji-02
"""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from boto3.dynamodb.conditions import Attr
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
)

# ============================================================
# Configuration
# ============================================================

RESULTS_TABLE = os.environ.get("RESULTS_TABLE", "ecg-inference-results")
REGION = "us-east-1"
OUTPUT_DIR = Path("results")

PIPELINES = ["cloud", "edge", "hybrid"]
CONDITIONS = ["stable", "degraded", "contention", "offline"]

DEVICE_IDS = {
    "cloud": "ecg-simulator-01",
    "edge": "edge-netaji-02",
    "hybrid": "edge-netaji-02",
}


# ============================================================
# DynamoDB fetch
# ============================================================

def fetch_all_results(device_ids: list[str]) -> pd.DataFrame:
    """Scan DynamoDB for all results from the given device IDs."""
    dynamodb = boto3.resource("dynamodb", region_name=REGION)
    table = dynamodb.Table(RESULTS_TABLE)

    all_items = []
    for device_id in device_ids:
        print(f"Fetching results for device_id={device_id}...")
        kwargs = {
            "FilterExpression": Attr("device_id").eq(device_id)
        }
        while True:
            response = table.scan(**kwargs)
            all_items.extend(response["Items"])
            print(f"  Fetched {len(response['Items'])} items (total so far: {len(all_items)})")
            if "LastEvaluatedKey" not in response:
                break
            kwargs["ExclusiveStartKey"] = response["LastEvaluatedKey"]

    print(f"\nTotal items fetched: {len(all_items)}")
    return pd.DataFrame(all_items)


# ============================================================
# Metric computation
# ============================================================

def safe_float(val, default=0.0):
    try:
        if val is None or str(val).strip() == '':
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def compute_classification_metrics(df: pd.DataFrame) -> dict:
    """Compute accuracy, F1, precision, recall from true_label vs final_prediction."""
    valid = df[
        df["true_label"].isin(["normal", "anomaly"]) &
        df["final_prediction"].isin(["normal", "anomaly"])
    ].copy()

    if len(valid) == 0:
        return {
            "n_valid": 0,
            "accuracy": None, "f1": None,
            "precision": None, "recall": None,
            "confusion_matrix": None,
        }

    y_true = (valid["true_label"] == "anomaly").astype(int)
    y_pred = (valid["final_prediction"] == "anomaly").astype(int)

    cm = confusion_matrix(y_true, y_pred).tolist()

    return {
        "n_valid": len(valid),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "confusion_matrix": cm,
    }


def compute_latency_metrics(df: pd.DataFrame) -> dict:
    """Compute mean/median/p95 latency for inference_ms and e2e_ms."""
    inf_ms = df["inference_ms"].apply(safe_float).replace(0.0, np.nan).dropna()
    e2e_ms = df["e2e_ms"].apply(safe_float).replace(0.0, np.nan).dropna()

    def stats(s):
        if len(s) == 0:
            return {"mean": None, "median": None, "p95": None}
        return {
            "mean": round(float(s.mean()), 2),
            "median": round(float(s.median()), 2),
            "p95": round(float(s.quantile(0.95)), 2),
        }

    return {
        "inference_ms": stats(inf_ms),
        "e2e_ms": stats(e2e_ms),
    }


def compute_bandwidth_metrics(df: pd.DataFrame) -> dict:
    """Compute mean payload bytes per window (only cloud-routed windows send ecg_samples)."""
    bytes_col = df["payload_bytes"].apply(safe_float).astype(float)
    cloud_routed = bytes_col[bytes_col > 0]
    all_windows = bytes_col

    return {
        "mean_bytes_per_window_sent": round(float(cloud_routed.mean()), 2) if len(cloud_routed) > 0 else 0,
        "mean_bytes_per_window_all": round(float(all_windows.mean()), 2) if len(all_windows) > 0 else 0,
        "total_bytes_transmitted": int(float(all_windows.sum())),
        "n_windows_transmitted": int(len(cloud_routed)),
        "n_windows_edge_only": int((bytes_col == 0).sum()),
    }


def compute_resilience(df: pd.DataFrame, total_attempted: int) -> dict:
    """% of windows that returned a valid prediction."""
    valid = df[df["final_prediction"].isin(["normal", "anomaly"])]
    pct = round(100 * len(valid) / total_attempted, 2) if total_attempted > 0 else 0.0
    return {
        "total_attempted": total_attempted,
        "total_processed": len(valid),
        "resilience_pct": pct,
    }


def compute_route_breakdown(df: pd.DataFrame) -> dict:
    """Route reason and severity zone distribution for hybrid pipeline."""
    if "route_reason" not in df.columns:
        return {}

    reason_counts = (
        df[df["route_reason"] != "none"]["route_reason"]
        .value_counts()
        .to_dict()
    )
    severity_counts = (
        df[df["severity_zone"] != "none"]["severity_zone"]
        .value_counts()
        .to_dict()
    )
    route_counts = (
        df[df["route_decision"] != "none"]["route_decision"]
        .value_counts()
        .to_dict()
    )

    total = len(df)
    return {
        "route_reason_counts": reason_counts,
        "route_reason_pct": {
            k: round(100 * v / total, 2) for k, v in reason_counts.items()
        },
        "severity_zone_counts": severity_counts,
        "severity_zone_pct": {
            k: round(100 * v / total, 2) for k, v in severity_counts.items()
        },
        "route_decision_counts": route_counts,
        "route_decision_pct": {
            k: round(100 * v / total, 2) for k, v in route_counts.items()
        },
    }


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Compute experiment metrics from DynamoDB")
    parser.add_argument(
        "--device-ids",
        nargs="+",
        default=list(set(DEVICE_IDS.values())),
        help="Device IDs to fetch from DynamoDB",
    )
    parser.add_argument(
        "--num-windows",
        type=int,
        default=500,
        help="Expected windows per pipeline x condition run (for resilience metric)",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)

    # Fetch all results
    df = fetch_all_results(args.device_ids)

    if df.empty:
        print("No results found in DynamoDB. Have experiments been run?")
        return

    print(f"\nColumns: {list(df.columns)}")
    print(f"Pipelines found: {df['pipeline'].unique()}")
    print(f"Conditions found: {df['network_condition'].unique()}\n")

    # ---- Compute metrics per pipeline x condition ----
    metrics = {}
    rows = []

    for pipeline in PIPELINES:
        metrics[pipeline] = {}
        for condition in CONDITIONS:
            subset = df[
                (df["pipeline"] == pipeline) &
                (df["network_condition"] == condition)
            ]

            print(f"  {pipeline} x {condition}: {len(subset)} rows")

            m = {
                "n_rows": len(subset),
                "classification": compute_classification_metrics(subset),
                "latency": compute_latency_metrics(subset),
                "bandwidth": compute_bandwidth_metrics(subset),
                "resilience": compute_resilience(subset, args.num_windows),
            }

            if pipeline == "hybrid":
                m["routing"] = compute_route_breakdown(subset)

            metrics[pipeline][condition] = m

            # Flat row for CSV
            clf = m["classification"]
            lat = m["latency"]
            bw = m["bandwidth"]
            res = m["resilience"]
            rows.append({
                "pipeline": pipeline,
                "condition": condition,
                "n_rows": m["n_rows"],
                "accuracy": clf.get("accuracy"),
                "f1": clf.get("f1"),
                "precision": clf.get("precision"),
                "recall": clf.get("recall"),
                "inference_ms_mean": lat["inference_ms"]["mean"],
                "inference_ms_p95": lat["inference_ms"]["p95"],
                "e2e_ms_mean": lat["e2e_ms"]["mean"],
                "e2e_ms_p95": lat["e2e_ms"]["p95"],
                "mean_bytes_per_window": bw["mean_bytes_per_window_all"],
                "total_bytes_transmitted": bw["total_bytes_transmitted"],
                "resilience_pct": res["resilience_pct"],
            })

    # ---- Save outputs ----
    metrics_path = OUTPUT_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"\nSaved metrics to {metrics_path}")

    csv_path = OUTPUT_DIR / "metrics.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"Saved flat metrics to {csv_path}")

    # ---- Print summary table ----
    print("\n=== Summary ===")
    summary_df = pd.DataFrame(rows)[
        ["pipeline", "condition", "n_rows", "accuracy", "f1",
         "e2e_ms_mean", "mean_bytes_per_window", "resilience_pct"]
    ]
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()