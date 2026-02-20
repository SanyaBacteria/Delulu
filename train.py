"""Train the tiny 1D-CNN on MIT-BIH with inter-patient split.

Improvements over baseline:
  1. Focal loss — focuses learning on hard, misclassified minority examples
  2. Online data augmentation — noise, time-shift, amplitude scaling, etc.
  3. Aggressive SMOTE — ADASYN with high oversampling ratios for S, F, Q
  4. Boosted class weights — extra weight for extremely rare classes
"""

import os
import numpy as np
import tensorflow as tf

from config import (
    EPOCHS, BATCH_SIZE, LEARNING_RATE, VALIDATION_SPLIT,
    EARLY_STOPPING_PATIENCE, LR_REDUCE_PATIENCE, LR_REDUCE_FACTOR,
    KERAS_MODEL_PATH, OUTPUT_DIR, NUM_CLASSES,
)
from dataset import build_dataset, apply_smote, compute_weights, print_distribution
from model import build_model
from focal_loss import SparseCategoricalFocalLoss, compute_focal_alpha
from augmentation import AugmentedDataGenerator


def train(use_focal_loss=True, use_augmentation=True, smote_strategy="aggressive"):
    """Run full training pipeline with all improvements.

    Args:
        use_focal_loss: Use focal loss instead of cross-entropy
        use_augmentation: Use online data augmentation
        smote_strategy: SMOTE strategy ('basic', 'aggressive', 'custom')
    """
    # Load data
    X_train, y_train, X_test, y_test = build_dataset()
    print_distribution(y_train, "Original training set")

    # Apply SMOTE with aggressive strategy
    print(f"\nApplying SMOTE oversampling (strategy='{smote_strategy}')...")
    X_train, y_train = apply_smote(X_train, y_train, strategy=smote_strategy)
    print_distribution(y_train, "After SMOTE")

    # Compute class weights with minority boost
    class_weights = compute_weights(y_train, boost_minority=True)
    print(f"\nClass weights: {class_weights}")

    # Build model
    model = build_model()

    # Choose loss function
    if use_focal_loss:
        alpha = compute_focal_alpha(y_train, num_classes=NUM_CLASSES)
        print(f"Focal loss alpha: {[f'{a:.3f}' for a in alpha]}")
        loss_fn = SparseCategoricalFocalLoss(gamma=2.0, alpha=alpha)
        print("Using: Focal Loss (gamma=2.0)")
    else:
        loss_fn = "sparse_categorical_crossentropy"
        print("Using: Standard Cross-Entropy")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    model.summary()

    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=LR_REDUCE_FACTOR,
            patience=LR_REDUCE_PATIENCE,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            KERAS_MODEL_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    # Split validation set BEFORE creating generator
    n_val = int(len(X_train) * VALIDATION_SPLIT)
    indices = np.random.permutation(len(X_train))
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]

    X_val = X_train[val_indices]
    y_val = y_train[val_indices]
    X_train_split = X_train[train_indices]
    y_train_split = y_train[train_indices]

    print(f"\nTraining samples: {len(X_train_split)}")
    print(f"Validation samples: {len(X_val)}")

    # Train
    print(f"\nTraining for up to {EPOCHS} epochs...")
    if use_augmentation:
        print("Online data augmentation: ENABLED (p=0.5, minority_boost=True)")
        train_gen = AugmentedDataGenerator(
            X_train_split, y_train_split,
            batch_size=BATCH_SIZE,
            augment=True,
            p_augment=0.5,
            minority_boost=True,
        )
        history = model.fit(
            train_gen,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1,
        )
    else:
        print("Online data augmentation: DISABLED")
        history = model.fit(
            X_train_split, y_train_split,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1,
        )

    # Save training history
    hist_path = os.path.join(OUTPUT_DIR, "training_history.npz")
    np.savez(hist_path, **{k: np.array(v) for k, v in history.history.items()})
    print(f"Training history saved to {hist_path}")

    # Quick evaluation on test set
    print("\nEvaluating on DS2 test set...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")

    return model, history


if __name__ == "__main__":
    train()
