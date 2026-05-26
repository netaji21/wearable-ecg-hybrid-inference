"""
Orchestrate all 12 pipeline x condition experiment runs.

Drives a sequential sweep: for each chosen pipeline (cloud, edge, hybrid),
runs all four network conditions (stable, degraded, contention, offline)
at 500 windows each. The full 3 x 4 = 12 cell sweep produces the
6,000-window evaluation that all results in the paper come from.

In the original deployment, the cloud pipeline ran from Rafa's machine
and the edge + hybrid pipelines ran from Netaji's EC2 instance, each
with its own IoT Thing and certificate bundle. Splitting by --pipeline
flag here mirrors that split. On a single machine with all three
certificate bundles staged, --pipeline all runs everything end-to-end.

Usage:
  # Run cloud-only pipeline (originally on Rafa's machine):
  python run_experiments.py --pipeline cloud

  # Run edge + hybrid pipelines (originally on Netaji's machine):
  python run_experiments.py --pipeline edge
  python run_experiments.py --pipeline hybrid

  # Run all pipelines (works on any host with all three cert bundles):
  python run_experiments.py --pipeline all

After every run finishes, pull results with:
  python scripts/compute_metrics.py
"""

import argparse
import subprocess
import sys
import time

# ============================================================
# Configuration
# ============================================================

# Paper uses 500 windows per (pipeline, condition) cell. Lower this for
# quick smoke tests; do not increase beyond the size of the test split.
NUM_WINDOWS = 500

# Pacing between successive MQTT publishes within a run. The default 0.1 s
# is fast enough to finish 500 windows in under a minute (under the
# stable condition) while still being polite to the broker.
THROTTLE = 0.1

CONDITIONS = ["stable", "degraded", "contention", "offline"]

# Pause between (pipeline, condition) runs so in-flight MQTT publishes
# from the previous run finish landing in DynamoDB before the next run
# starts overwriting on the same partition.
BETWEEN_RUN_SLEEP = 5


# ============================================================
# Runners (thin subprocess wrappers, one per pipeline type)
# ============================================================

def run_cloud(condition: str) -> None:
    """Run cloud-only pipeline for one condition."""
    cmd = [
        sys.executable, "cloud_simulator.py",
        "--condition", condition,
        "--num-windows", str(NUM_WINDOWS),
        "--throttle", str(THROTTLE),
        "--seed", "42",
    ]
    print(f"\n>>> Cloud | {condition} | {NUM_WINDOWS} windows")
    print(f"    {' '.join(cmd)}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        # Don't abort the sweep on a single bad run — log and continue
        # so the other 11 runs still complete.
        print(f"WARNING: cloud run exited with code {result.returncode}")


def run_edge_or_hybrid(pipeline: str, condition: str) -> None:
    """Run edge or hybrid pipeline for one condition.

    Both pipelines share the same script (adaptive_offloading.py); the
    --pipeline flag selects between them, and the edge path short-circuits
    the routing decision.
    """
    cmd = [
        sys.executable, "edge-component/adaptive_offloading.py",
        "--pipeline", pipeline,
        "--condition", condition,
        "--num-windows", str(NUM_WINDOWS),
        "--throttle", str(THROTTLE),
        "--seed", "42",
    ]
    print(f"\n>>> {pipeline.capitalize()} | {condition} | {NUM_WINDOWS} windows")
    print(f"    {' '.join(cmd)}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"WARNING: {pipeline} run exited with code {result.returncode}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Run all experiments")
    parser.add_argument(
        "--pipeline",
        choices=["cloud", "edge", "hybrid", "all"],
        required=True,
        help="Which pipeline(s) to run",
    )
    args = parser.parse_args()

    pipelines = (
        ["cloud", "edge", "hybrid"] if args.pipeline == "all"
        else [args.pipeline]
    )

    total_runs = len(pipelines) * len(CONDITIONS)
    run_num = 0
    started_at = time.time()

    print(f"=== Experiment Runner ===")
    print(f"Pipelines: {pipelines}")
    print(f"Conditions: {CONDITIONS}")
    print(f"Windows per run: {NUM_WINDOWS}")
    print(f"Total runs: {total_runs}\n")

    for pipeline in pipelines:
        for condition in CONDITIONS:
            run_num += 1
            print(f"\n{'='*60}")
            print(f"Run {run_num}/{total_runs}: {pipeline} x {condition}")
            print(f"{'='*60}")

            if pipeline == "cloud":
                run_cloud(condition)
            else:
                run_edge_or_hybrid(pipeline, condition)

            if run_num < total_runs:
                print(f"\nSleeping {BETWEEN_RUN_SLEEP}s before next run...")
                time.sleep(BETWEEN_RUN_SLEEP)

    elapsed = time.time() - started_at
    print(f"\n{'='*60}")
    print(f"All runs complete. Total time: {elapsed:.1f}s")
    print(f"Run compute_metrics.py to pull results from DynamoDB.")


if __name__ == "__main__":
    main()
