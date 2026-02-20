"""Evaluate trained model on DS2 test set with detailed per-class metrics."""

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from config import KERAS_MODEL_PATH, CLASS_NAMES, NUM_CLASSES
from dataset import build_dataset, print_distribution
from focal_loss import SparseCategoricalFocalLoss


def evaluate_model(model=None, model_path=KERAS_MODEL_PATH):
    """Evaluate model on DS2 test set."""
    if model is None:
        print(f"Loading model from {model_path}")
        model = tf.keras.models.load_model(
            model_path,
            custom_objects={"SparseCategoricalFocalLoss": SparseCategoricalFocalLoss},
        )

    _, _, X_test, y_test = build_dataset()
    print_distribution(y_test, "DS2 Test set")

    # Predict
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)

    # Classification report
    print("\n" + "=" * 60)
    print("Classification Report (Inter-Patient, DS2)")
    print("=" * 60)
    print(classification_report(
        y_test, y_pred,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    ))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=range(NUM_CLASSES))
    print("Confusion Matrix:")
    print(f"{'':>8}", end="")
    for name in CLASS_NAMES:
        print(f"{name:>8}", end="")
    print()
    for i, row in enumerate(cm):
        print(f"{CLASS_NAMES[i]:>8}", end="")
        for val in row:
            print(f"{val:>8d}", end="")
        print()

    # Overall accuracy
    accuracy = np.sum(y_pred == y_test) / len(y_test)
    print(f"\nOverall accuracy: {accuracy:.4f}")

    # Per-class sensitivity (recall) and positive predictivity (precision)
    print("\nPer-class metrics (AAMI EC57):")
    for i in range(NUM_CLASSES):
        tp = cm[i, i]
        fn = np.sum(cm[i, :]) - tp
        fp = np.sum(cm[:, i]) - tp
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
        print(f"  {CLASS_NAMES[i]}: Sensitivity={sensitivity:.4f}, PPV={ppv:.4f}")

    return y_pred, y_pred_proba


if __name__ == "__main__":
    evaluate_model()
