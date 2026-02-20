"""Tiny 1D-CNN for ECG beat classification on Arduino Uno.

Architecture designed to fit in:
  - Flash: ~1.3KB INT8 weights (out of 32KB)
  - SRAM: ~1KB peak activations (out of 2KB)

Total params: ~1,317
"""

import tensorflow as tf
from tensorflow.keras import layers, models

from config import BEAT_WINDOW, NUM_CLASSES


def build_model(input_length=BEAT_WINDOW, num_classes=NUM_CLASSES):
    """Build the tiny 1D-CNN classifier.

    Layer breakdown:
        Conv1D(8, k=5, s=2): 128x1 -> 62x8   (48 params)
        Conv1D(16, k=3, s=2): 62x8 -> 30x16   (400 params)
        Conv1D(16, k=3, s=2): 30x16 -> 14x16  (784 params)
        GlobalAveragePooling1D: 14x16 -> 16
        Dense(5): 16 -> 5                      (85 params)

    Total: 1,317 parameters
    """
    model = models.Sequential([
        layers.Input(shape=(input_length, 1)),

        layers.Conv1D(8, kernel_size=5, strides=2, padding="valid",
                      activation="relu", name="conv1"),

        layers.Conv1D(16, kernel_size=3, strides=2, padding="valid",
                      activation="relu", name="conv2"),

        layers.Conv1D(16, kernel_size=3, strides=2, padding="valid",
                      activation="relu", name="conv3"),

        layers.GlobalAveragePooling1D(name="gap"),

        layers.Dense(num_classes, activation="softmax", name="dense_out"),
    ])

    return model


def print_model_summary():
    """Print model summary with memory estimates."""
    model = build_model()
    model.summary()

    total_params = model.count_params()
    print(f"\nMemory estimates (INT8 quantized):")
    print(f"  Weights in flash: ~{total_params} bytes")
    print(f"  Biases (INT32):   ~{(8+16+16+5)*4} bytes")
    print(f"  Total flash:      ~{total_params + (8+16+16+5)*4} bytes")
    print(f"\nActivation buffers (INT8):")
    print(f"  Conv1 output: 62 x 8  = 496 bytes")
    print(f"  Conv2 output: 30 x 16 = 480 bytes")
    print(f"  Conv3 output: 14 x 16 = 224 bytes")
    print(f"  Peak SRAM (ping-pong): ~1024 bytes")


if __name__ == "__main__":
    print_model_summary()
