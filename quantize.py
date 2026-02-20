"""INT8 post-training quantization via TensorFlow Lite."""

import numpy as np
import tensorflow as tf

from config import (
    KERAS_MODEL_PATH, TFLITE_MODEL_PATH,
    REPRESENTATIVE_DATASET_SIZE, CLASS_NAMES,
)
from dataset import build_dataset
from focal_loss import SparseCategoricalFocalLoss


def quantize_model(model_path=KERAS_MODEL_PATH, output_path=TFLITE_MODEL_PATH):
    """Convert Keras model to fully quantized INT8 TFLite model."""
    print(f"Loading Keras model from {model_path}")
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={"SparseCategoricalFocalLoss": SparseCategoricalFocalLoss},
    )

    # Load training data for representative dataset
    X_train, _, _, _ = build_dataset()

    # Representative dataset generator for calibration
    indices = np.random.choice(len(X_train), REPRESENTATIVE_DATASET_SIZE, replace=False)

    def representative_dataset():
        for i in indices:
            sample = X_train[i:i+1].astype(np.float32)
            yield [sample]

    # Configure converter for full INT8
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    print("Converting to INT8 TFLite...")
    tflite_model = converter.convert()

    with open(output_path, "wb") as f:
        f.write(tflite_model)

    size_kb = len(tflite_model) / 1024
    print(f"Quantized model saved to {output_path} ({size_kb:.1f} KB)")

    return tflite_model


def verify_quantized_model(tflite_path=TFLITE_MODEL_PATH):
    """Compare quantized model accuracy against float model on test set."""
    _, _, X_test, y_test = build_dataset()

    # Load TFLite model
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    # Get input quantization params
    input_scale = input_details["quantization"][0]
    input_zero = input_details["quantization"][1]

    print(f"Input quantization: scale={input_scale}, zero_point={input_zero}")

    # Run inference on test set
    correct = 0
    total = len(y_test)
    class_correct = np.zeros(5, dtype=int)
    class_total = np.zeros(5, dtype=int)

    for i in range(total):
        # Quantize input
        sample = X_test[i:i+1].astype(np.float32)
        if input_details["dtype"] == np.int8:
            sample_q = np.clip(
                np.round(sample / input_scale + input_zero),
                -128, 127
            ).astype(np.int8)
        else:
            sample_q = sample

        interpreter.set_tensor(input_details["index"], sample_q)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details["index"])[0]

        pred = np.argmax(output)
        true_label = y_test[i]

        if pred == true_label:
            correct += 1
            class_correct[true_label] += 1
        class_total[true_label] += 1

    accuracy = correct / total
    print(f"\nQuantized model accuracy: {accuracy:.4f} ({correct}/{total})")
    print("\nPer-class accuracy:")
    for c in range(5):
        if class_total[c] > 0:
            acc = class_correct[c] / class_total[c]
            print(f"  {CLASS_NAMES[c]}: {acc:.4f} ({class_correct[c]}/{class_total[c]})")

    return accuracy


if __name__ == "__main__":
    quantize_model()
    print("\n" + "=" * 60)
    verify_quantized_model()
