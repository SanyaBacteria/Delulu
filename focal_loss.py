"""Focal Loss for handling severe class imbalance.

Focal loss down-weights well-classified (easy) examples and focuses
training on hard, misclassified examples. This is critical for ECG
classification where N class dominates (~90%) and the model can achieve
high accuracy by simply predicting N for everything.

Reference: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017

Formula:
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

where:
    p_t = predicted probability of the true class
    alpha_t = per-class balancing weight
    gamma = focusing parameter (gamma=0 reduces to standard cross-entropy)
"""

import tensorflow as tf
import numpy as np


class SparseCategoricalFocalLoss(tf.keras.losses.Loss):
    """Sparse categorical focal loss for integer-labeled data.

    Args:
        gamma: Focusing parameter. Higher gamma = more focus on hard examples.
            gamma=0 → standard cross-entropy
            gamma=1 → mild focusing
            gamma=2 → strong focusing (recommended for severe imbalance)
            gamma=5 → very aggressive focusing
        alpha: Per-class weights as a list/array of length num_classes.
            If None, all classes are weighted equally.
        from_logits: Whether predictions are raw logits (True) or
            probabilities after softmax (False).
    """

    def __init__(self, gamma=2.0, alpha=None, from_logits=False, **kwargs):
        kwargs.setdefault("name", "focal_loss")
        super().__init__(**kwargs)
        self.gamma = gamma
        self.alpha = alpha
        self.from_logits = from_logits

    def call(self, y_true, y_pred):
        # Convert to float32
        y_true = tf.cast(y_true, tf.int32)
        y_pred = tf.cast(y_pred, tf.float32)

        # If from logits, apply softmax
        if self.from_logits:
            y_pred = tf.nn.softmax(y_pred, axis=-1)

        # Clip to prevent log(0)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        # Get the predicted probability of the true class
        # y_true shape: [batch_size] or [batch_size, 1]
        y_true = tf.reshape(y_true, [-1])
        batch_size = tf.shape(y_pred)[0]
        indices = tf.stack([tf.range(batch_size), y_true], axis=1)
        p_t = tf.gather_nd(y_pred, indices)

        # Focal weight: (1 - p_t)^gamma
        focal_weight = tf.pow(1.0 - p_t, self.gamma)

        # Cross-entropy component: -log(p_t)
        ce = -tf.math.log(p_t)

        # Apply per-class alpha weights
        if self.alpha is not None:
            alpha_tensor = tf.constant(self.alpha, dtype=tf.float32)
            alpha_t = tf.gather(alpha_tensor, y_true)
            loss = alpha_t * focal_weight * ce
        else:
            loss = focal_weight * ce

        return tf.reduce_mean(loss)

    def get_config(self):
        config = super().get_config()
        config.update({
            "gamma": self.gamma,
            "alpha": self.alpha if self.alpha is None else list(self.alpha),
            "from_logits": self.from_logits,
        })
        return config


def compute_focal_alpha(y_train, num_classes=5, beta=0.999):
    """Compute per-class alpha weights using effective number of samples.

    Uses the "effective number of samples" approach from
    Cui et al., "Class-Balanced Loss Based on Effective Number of Samples"
    CVPR 2019.

    E_n = (1 - beta^n) / (1 - beta)

    This gives smoother weights than simple inverse-frequency for
    extreme imbalances.

    Args:
        y_train: array of class labels
        num_classes: number of classes
        beta: smoothing parameter (0.999 works well for most cases)

    Returns:
        alpha: array of per-class weights normalized to sum to num_classes
    """
    _, counts = np.unique(y_train, return_counts=True)

    # Pad with zeros if some classes are missing
    class_counts = np.zeros(num_classes)
    unique_classes, unique_counts = np.unique(y_train, return_counts=True)
    for cls, cnt in zip(unique_classes, unique_counts):
        class_counts[cls] = cnt

    # Effective number
    effective_num = (1.0 - np.power(beta, class_counts)) / (1.0 - beta)
    effective_num = np.maximum(effective_num, 1.0)  # Prevent division by zero

    # Inverse effective number, normalized
    alpha = 1.0 / effective_num
    alpha = alpha / alpha.sum() * num_classes  # Normalize to sum to num_classes

    return alpha.tolist()


if __name__ == "__main__":
    # Quick test
    from dataset import build_dataset

    _, y_train, _, _ = build_dataset()

    alpha = compute_focal_alpha(y_train)
    print(f"Focal alpha weights: {alpha}")
    print(f"Sum: {sum(alpha):.2f} (should be {5})")

    # Test the loss function
    loss_fn = SparseCategoricalFocalLoss(gamma=2.0, alpha=alpha)

    # Simulate predictions
    y_true = tf.constant([0, 1, 2, 3, 4])
    y_pred = tf.constant([
        [0.9, 0.02, 0.03, 0.03, 0.02],  # Confident correct (N)
        [0.7, 0.1, 0.1, 0.05, 0.05],      # Misclassified as N (S)
        [0.1, 0.1, 0.6, 0.1, 0.1],        # Somewhat confident (V)
        [0.3, 0.2, 0.2, 0.2, 0.1],        # Uncertain (F)
        [0.5, 0.1, 0.1, 0.1, 0.2],        # Misclassified (Q)
    ])

    loss = loss_fn(y_true, y_pred)
    print(f"\nFocal loss: {loss.numpy():.4f}")

    # Compare with standard CE
    ce_loss = tf.keras.losses.SparseCategoricalCrossentropy()(y_true, y_pred)
    print(f"Standard CE: {ce_loss.numpy():.4f}")
