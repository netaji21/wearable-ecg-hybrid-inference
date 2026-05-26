"""
Train the Hannun-style 1D ResNet that runs in the cloud Lambda.

Architecture: a 34-layer 1D residual network with progressively widening
filters (32 -> 64 -> 128 -> 256), batch normalization, dropout, and
skip connections, ending in global average pooling and a sigmoid head.
About 9.3 million parameters. This is our reproduction of the network
from Hannun et al. (2019), adapted for binary anomaly detection on
MIT-BIH.

This is the high-accuracy reference model: ~F1 0.604 on the test split,
~328 ms per inference (warm), well above what fits on a wearable. The
hybrid pipeline calls this model only for the windows the edge model
flagged as ambiguous or anomalous and only when the network can support
the round trip.

Output: models/cloud/cloud_model.keras (loaded by cloud-lambda/lambda_function.py
inside the deployed container image).

Run with:
    python models/cloud/train_cloud_model.py
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# ============================================================
# Configuration
# ============================================================
PROCESSED_DIR = "data/processed"
MODEL_DIR = "models/cloud"

BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-3
DROPOUT_RATE = 0.2
# Wide kernels match the Hannun architecture: ECG features span 50-100 ms
# at 360 Hz, so receptive fields of 16+ samples cover meaningful waveform
# segments.
KERNEL_SIZE = 16
INITIAL_FILTERS = 32

# ============================================================
# Setup
# ============================================================
def ensure_dirs():
    os.makedirs(MODEL_DIR, exist_ok=True)

# ============================================================
# Load data
# ============================================================
def load_data():
    X_train = np.load(os.path.join(PROCESSED_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(PROCESSED_DIR, "y_train.npy"))

    X_val = np.load(os.path.join(PROCESSED_DIR, "X_val.npy"))
    y_val = np.load(os.path.join(PROCESSED_DIR, "y_val.npy"))

    X_test = np.load(os.path.join(PROCESSED_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(PROCESSED_DIR, "y_test.npy"))

    # Add channel dimension for Conv1D: (samples, length, channels)
    X_train = X_train[..., np.newaxis]
    X_val = X_val[..., np.newaxis]
    X_test = X_test[..., np.newaxis]

    return X_train, y_train, X_val, y_val, X_test, y_test

# ============================================================
# Residual building blocks
# ============================================================
def residual_block(x, filters, kernel_size=16, stride=1, dropout_rate=0.2):
    """One pre-activation residual block (BN -> ReLU -> Conv x 2 + skip).

    Pre-activation (BN+ReLU before Conv) is the He et al. (2016) v2
    variant that trains more stably than the post-activation original.
    The skip path uses a 1x1 conv whenever stride > 1 or the channel count
    changes, which preserves the additive shape match for the residual.
    """
    shortcut = x

    # Main path
    y = layers.BatchNormalization()(x)
    y = layers.Activation("relu")(y)
    y = layers.Conv1D(
        filters=filters,
        kernel_size=kernel_size,
        strides=stride,
        padding="same",
        kernel_initializer="he_normal"
    )(y)

    y = layers.BatchNormalization()(y)
    y = layers.Activation("relu")(y)
    y = layers.Dropout(dropout_rate)(y)
    y = layers.Conv1D(
        filters=filters,
        kernel_size=kernel_size,
        strides=1,
        padding="same",
        kernel_initializer="he_normal"
    )(y)

    # Shortcut path
    if stride != 1 or x.shape[-1] != filters:
        shortcut = layers.Conv1D(
            filters=filters,
            kernel_size=1,
            strides=stride,
            padding="same",
            kernel_initializer="he_normal"
        )(shortcut)

    out = layers.Add()([shortcut, y])
    return out

def build_cloud_model(input_shape=(3600, 1)):
    inputs = layers.Input(shape=input_shape, name="input")

    # Initial conv block
    x = layers.Conv1D(
        filters=INITIAL_FILTERS,
        kernel_size=KERNEL_SIZE,
        strides=1,
        padding="same",
        kernel_initializer="he_normal"
    )(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    # Residual stack inspired by physhik/awni Hannun-style model
    x = residual_block(x, filters=32, kernel_size=KERNEL_SIZE, stride=1, dropout_rate=DROPOUT_RATE)
    x = residual_block(x, filters=32, kernel_size=KERNEL_SIZE, stride=2, dropout_rate=DROPOUT_RATE)

    x = residual_block(x, filters=64, kernel_size=KERNEL_SIZE, stride=1, dropout_rate=DROPOUT_RATE)
    x = residual_block(x, filters=64, kernel_size=KERNEL_SIZE, stride=2, dropout_rate=DROPOUT_RATE)

    x = residual_block(x, filters=128, kernel_size=KERNEL_SIZE, stride=1, dropout_rate=DROPOUT_RATE)
    x = residual_block(x, filters=128, kernel_size=KERNEL_SIZE, stride=2, dropout_rate=DROPOUT_RATE)

    x = residual_block(x, filters=256, kernel_size=KERNEL_SIZE, stride=1, dropout_rate=DROPOUT_RATE)
    x = residual_block(x, filters=256, kernel_size=KERNEL_SIZE, stride=2, dropout_rate=DROPOUT_RATE)

    x = residual_block(x, filters=256, kernel_size=KERNEL_SIZE, stride=1, dropout_rate=DROPOUT_RATE)
    x = residual_block(x, filters=256, kernel_size=KERNEL_SIZE, stride=1, dropout_rate=DROPOUT_RATE)

    # Output block
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(1, activation="sigmoid", name="output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="cloud_resnet_ecg")
    return model

# ============================================================
# Main
# ============================================================
def main():
    ensure_dirs()

    X_train, y_train, X_val, y_val, X_test, y_test = load_data()

    print("Shapes:")
    print("X_train:", X_train.shape, "y_train:", y_train.shape)
    print("X_val:", X_val.shape, "y_val:", y_val.shape)
    print("X_test:", X_test.shape, "y_test:", y_test.shape)

    model = build_cloud_model(input_shape=(X_train.shape[1], X_train.shape[2]))
    model.summary()

    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)

    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall")
        ]
    )

    checkpoint_path = os.path.join(MODEL_DIR, "best_cloud_model.keras")
    final_model_path = os.path.join(MODEL_DIR, "cloud_model.keras")
    history_path = os.path.join(MODEL_DIR, "training_history.npz")

    callback_list = [
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True
        ),
        callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            save_best_only=True
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6
        )
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callback_list,
        verbose=1
    )

    results = model.evaluate(X_test, y_test, verbose=1)
    print("\nCloud model test results:")
    for name, value in zip(model.metrics_names, results):
        print(f"{name}: {value:.4f}")

    model.save(final_model_path)
    print(f"Saved trained cloud model to {final_model_path}")

    np.savez(history_path, **history.history)
    print(f"Saved training history to {history_path}")

if __name__ == "__main__":
    main()