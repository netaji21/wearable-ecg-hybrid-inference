"""
Offline evaluation of the cloud ResNet on the held-out test split.

Loads the trained cloud_model.keras, scores it on X_test/y_test, and
writes both a metrics JSON (accuracy, precision, recall, F1, AUC,
confusion matrix) and a set of figures (confusion matrix, ROC curve).
Outputs land under outputs/metrics/ and outputs/figures/.

This is a model-quality check used during development. The live
evaluation that produces the numbers reported in the paper goes through
the deployed Lambda + DynamoDB pipeline; see scripts/compute_metrics.py.

Run with:
    python models/cloud/evaluate_cloud_model.py
"""

import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

# ============================================================
# Configuration
# ============================================================
PROCESSED_DIR = "data/processed"
MODEL_PATH = "models/cloud/cloud_model.keras"
OUTPUT_DIR = "outputs/metrics"
FIGURE_DIR = "outputs/figures"

# Anomaly decision threshold. 0.5 matches what the deployed Lambda uses;
# changing it here means the offline and online numbers would diverge.
THRESHOLD = 0.5

# ============================================================
# Setup
# ============================================================
def ensure_dirs():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)

# ============================================================
# Load data
# ============================================================
def load_test_data():
    X_test = np.load(os.path.join(PROCESSED_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(PROCESSED_DIR, "y_test.npy"))

    # Add channel dimension for Conv1D
    X_test = X_test[..., np.newaxis]

    return X_test, y_test

# ============================================================
# Plot confusion matrix
# ============================================================
def save_confusion_matrix(cm, output_path):
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Normal", "Anomalous"]
    )
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Cloud Model Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

# ============================================================
# Plot ROC curve
# ============================================================
def save_roc_curve(y_true, y_probs, output_path):
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Cloud Model ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    return roc_auc

# ============================================================
# Main evaluation
# ============================================================
def main():
    ensure_dirs()

    # Load data and model
    X_test, y_test = load_test_data()
    model = tf.keras.models.load_model(MODEL_PATH)

    print("Loaded test data:")
    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)
    print(f"\nLoading model from: {MODEL_PATH}")

    # Predict probabilities
    y_probs = model.predict(X_test).flatten()

    # Convert probabilities to binary predictions
    y_pred = (y_probs >= THRESHOLD).astype(int)

    # Compute metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    roc_auc = save_roc_curve(
        y_test,
        y_probs,
        os.path.join(FIGURE_DIR, "cloud_roc_curve.png")
    )

    # Save metrics to JSON
    metrics = {
        "threshold": THRESHOLD,
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "confusion_matrix": cm.tolist()
    }

    metrics_path = os.path.join(OUTPUT_DIR, "cloud_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    # Save raw predictions
    predictions_path = os.path.join(OUTPUT_DIR, "cloud_predictions.npz")
    np.savez(predictions_path, y_test=y_test, y_probs=y_probs, y_pred=y_pred)

    # Save confusion matrix figure
    cm_path = os.path.join(FIGURE_DIR, "cloud_confusion_matrix.png")
    save_confusion_matrix(cm, cm_path)

    # Print results
    print("\nCloud Model Evaluation Results")
    print("--------------------------------")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC AUC  : {roc_auc:.4f}")
    print("\nConfusion Matrix:")
    print(cm)

    print(f"\nSaved metrics to: {metrics_path}")
    print(f"Saved predictions to: {predictions_path}")
    print(f"Saved confusion matrix figure to: {cm_path}")
    print(f"Saved ROC curve figure to: {os.path.join(FIGURE_DIR, 'cloud_roc_curve.png')}")

if __name__ == "__main__":
    main()