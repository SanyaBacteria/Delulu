"""Dataset construction: inter-patient split, SMOTE/ADASYN, class weights."""

import os
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.combine import SMOTETomek

from config import (
    DS1_RECORDS, DS2_RECORDS, NUM_CLASSES, CLASS_NAMES,
    OUTPUT_DIR, BEAT_WINDOW,
)
from preprocess import process_records


DATASET_CACHE = os.path.join(OUTPUT_DIR, "dataset_cache.npz")


def build_dataset(use_cache=True):
    """Build train/test datasets with inter-patient split.

    Returns:
        X_train, y_train, X_test, y_test as numpy arrays.
        X shape: [N, 128, 1], y shape: [N]
    """
    if use_cache and os.path.exists(DATASET_CACHE):
        print("Loading cached dataset...")
        data = np.load(DATASET_CACHE)
        return data["X_train"], data["y_train"], data["X_test"], data["y_test"]

    print("Processing DS1 (training) records...")
    X_train, y_train = process_records(DS1_RECORDS)

    print("Processing DS2 (testing) records...")
    X_test, y_test = process_records(DS2_RECORDS)

    # Add channel dimension [N, 128] -> [N, 128, 1]
    X_train = X_train[..., np.newaxis]
    X_test = X_test[..., np.newaxis]

    # Cache for faster reuse
    np.savez_compressed(
        DATASET_CACHE,
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test,
    )
    print(f"Dataset cached to {DATASET_CACHE}")

    return X_train, y_train, X_test, y_test


def apply_smote(X_train, y_train, strategy="aggressive"):
    """Apply oversampling to balance minority classes.

    Strategies:
        'basic': Standard SMOTE to equalize all classes (original behavior)
        'aggressive': ADASYN with high oversampling for minority classes,
            then SMOTETomek to clean boundary noise
        'custom': Specify exact per-class target counts

    SMOTE works on 2D data, so we flatten beats, apply, then reshape.
    """
    n_samples, seq_len, channels = X_train.shape
    X_flat = X_train.reshape(n_samples, -1)

    unique, counts = np.unique(y_train, return_counts=True)
    n_majority = counts.max()
    print(f"  Majority class count: {n_majority}")

    if strategy == "basic":
        # Original: equalize all classes
        sampler = SMOTE(random_state=42)

    elif strategy == "aggressive":
        # Step 1: Compute target counts
        # Bring minority classes much closer to majority
        # S, V: 50% of N; F, Q: 40% of N (they're very rare, need more boost)
        target = {}
        for cls, cnt in zip(unique, counts):
            if cls == 0:  # N - leave as is
                target[cls] = cnt
            elif cls in (1, 2):  # S, V - boost to 50% of N
                target[cls] = max(cnt, int(n_majority * 0.5))
            else:  # F, Q - boost to 40% of N
                target[cls] = max(cnt, int(n_majority * 0.4))

        print(f"  Target distribution: {target}")

        # Use ADASYN: focuses synthetic samples near decision boundary
        try:
            sampler = ADASYN(
                sampling_strategy=target,
                random_state=42,
                n_neighbors=5,
            )
        except ValueError:
            # ADASYN can fail if a class has too few samples for k-neighbors
            print("  ADASYN failed, falling back to SMOTE")
            sampler = SMOTE(
                sampling_strategy=target,
                random_state=42,
                k_neighbors=min(3, min(counts[counts > 0]) - 1),
            )

    elif strategy == "custom":
        # Fully equalized
        target_count = int(n_majority * 0.6)
        target = {cls: max(cnt, target_count) for cls, cnt in zip(unique, counts)}
        sampler = SMOTE(
            sampling_strategy=target,
            random_state=42,
            k_neighbors=min(5, min(counts[counts > 0]) - 1),
        )

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    X_resampled, y_resampled = sampler.fit_resample(X_flat, y_train)
    X_resampled = X_resampled.reshape(-1, seq_len, channels)

    return X_resampled.astype(np.float32), y_resampled


def compute_weights(y_train, boost_minority=True):
    """Compute class weights for the loss function.

    If boost_minority is True, applies extra weight to classes with
    the fewest samples (F, Q) to push the model harder on them.
    """
    weights = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=y_train)

    if boost_minority:
        unique, counts = np.unique(y_train, return_counts=True)
        count_map = dict(zip(unique, counts))
        median_count = np.median(counts)

        for cls in range(NUM_CLASSES):
            cnt = count_map.get(cls, 1)
            if cnt < median_count * 0.1:
                # Very rare class: extra 2x boost
                weights[cls] *= 2.0
            elif cnt < median_count * 0.3:
                # Rare class: extra 1.5x boost
                weights[cls] *= 1.5

    return dict(enumerate(weights))


def print_distribution(y, label="Dataset"):
    """Print class distribution."""
    unique, counts = np.unique(y, return_counts=True)
    total = len(y)
    print(f"\n{label} distribution ({total} total):")
    for cls_idx, count in zip(unique, counts):
        pct = 100.0 * count / total
        print(f"  {CLASS_NAMES[cls_idx]}: {count:>6d} ({pct:5.1f}%)")


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = build_dataset()

    print_distribution(y_train, "DS1 Training")
    print_distribution(y_test, "DS2 Testing")

    print(f"\nX_train shape: {X_train.shape}")
    print(f"X_test shape:  {X_test.shape}")

    # Show class weights
    weights = compute_weights(y_train)
    print(f"\nClass weights: {weights}")

    # Show SMOTE result
    X_smote, y_smote = apply_smote(X_train, y_train)
    print_distribution(y_smote, "After SMOTE")
