"""
TensorFlow Lite INT8 inference wrapper for the edge ECG model.

The edge model is a lightweight 1D CNN (three Conv1D blocks) trained on
MIT-BIH and exported to INT8-quantized TFLite. On a Linux laptop it runs
in roughly 0.4 ms per window, about 840 times faster than the cloud
ResNet. That speed differential is what makes "always run edge first,
then decide whether to also offload to cloud" practical: the edge pass
costs essentially nothing compared to the network round-trip it might
save.

INT8 quantization adds a small amount of plumbing to inference — inputs
have to be quantized to int8 with the model's stored scale and zero point
before invoke(), and outputs have to be dequantized back to a float
probability afterwards. This module hides that bookkeeping behind two
functions:

    load_model(path) -> interpreter
    run_local_inference(interpreter, window) -> (prediction, confidence_pct, ms)

The caller passes a single 3,600-sample ECG window (10 s at 360 Hz,
already preprocessed) and gets back a binary prediction (0=normal,
1=anomaly), an anomaly probability in [0, 100], and the wall-clock
inference time in milliseconds.
"""

import numpy as np
import tensorflow as tf
import time


def load_model(model_path: str = "edge_model_int8.tflite") -> tf.lite.Interpreter:
    """Load a TFLite model and allocate its tensors.

    Returning the interpreter (rather than wrapping it) lets the caller
    keep it alive across many windows in a streaming loop. Reloading the
    model per window would dominate the inference time.
    """
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter


def run_local_inference(interpreter, window_data):
    """Run one ECG window through the edge model.

    Args:
        interpreter:  a TFLite interpreter from load_model()
        window_data:  a single ECG window, expected to be 3,600 float samples
                      (the model reshapes to (1, 3600, 1) internally)

    Returns:
        prediction        (int):    1 = anomaly, 0 = normal (threshold 0.5)
        confidence_pct    (float):  anomaly probability scaled to [0, 100]
        inference_ms      (float):  wall-clock invoke() time in milliseconds

    The returned confidence is on a 0-100 scale because that is what the
    legacy callers in this codebase expect. adaptive_offloading.py divides
    by 100 to convert back to a probability before applying severity
    thresholds. Worth refactoring eventually, but changing it would touch
    several call sites.
    """
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # The TFLite model carries its expected input shape; reshape rather
    # than hardcoding (1, 3600, 1) so the same code works if the model is
    # ever retrained at a different window size.
    input_shape = input_details[0]['shape']
    input_data = np.array(window_data, dtype=np.float32).reshape(input_shape)

    # ---- INT8 quantization of the input ----
    # An INT8 model expects int8 inputs encoded via its calibration scale
    # and zero point: int8_value = (float_value / scale) + zero_point.
    # If the model was exported as float (scale == 0), skip this step.
    input_scale, input_zero_point = input_details[0]['quantization']
    if input_scale > 0:
        input_data = (input_data / input_scale) + input_zero_point
        input_data = np.clip(input_data, -128, 127).astype(np.int8)

    interpreter.set_tensor(input_details[0]['index'], input_data)

    # Time only invoke(), not the quantization or tensor I/O. This is the
    # number the paper reports as "edge inference latency" (~0.4 ms).
    start_time = time.time() * 1000
    interpreter.invoke()
    end_time = time.time() * 1000
    inference_ms = end_time - start_time

    # ---- Dequantize the output back to a float probability ----
    output_data = interpreter.get_tensor(output_details[0]['index'])
    prob = output_data[0][0]

    if output_details[0]['dtype'] == np.int8:
        out_scale, out_zero = output_details[0]['quantization']
        prob = (float(prob) - out_zero) * out_scale

    confidence_pct = float(prob * 100.0)
    prediction = 1 if prob > 0.5 else 0

    return prediction, confidence_pct, inference_ms
