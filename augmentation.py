"""Data augmentation for ECG beat signals.

Augmentations are applied online during training via a custom Keras
data generator, so they create new variations every epoch without
permanently inflating the dataset.

All augmentations preserve the z-scored shape of the beat and are
physiologically plausible for ECG signals.
"""

import numpy as np
import tensorflow as tf


def add_gaussian_noise(beat, sigma_range=(0.01, 0.15)):
    """Add random Gaussian noise to the beat.

    Simulates electrode noise and muscle artifact from the AD8232.
    """
    sigma = np.random.uniform(*sigma_range)
    noise = np.random.normal(0, sigma, beat.shape).astype(np.float32)
    return beat + noise


def amplitude_scale(beat, scale_range=(0.7, 1.3)):
    """Randomly scale the amplitude.

    Simulates varying electrode contact quality and patient-to-patient
    amplitude differences. Z-score normalization on Arduino partially
    handles this, but the model should still be robust to residual variation.
    """
    scale = np.random.uniform(*scale_range)
    return beat * scale


def time_shift(beat, max_shift=10):
    """Randomly shift the beat left or right by a few samples.

    Simulates imprecise R-peak detection on Arduino (the simplified
    detector may be off by a few samples compared to MIT-BIH annotations).
    """
    shift = np.random.randint(-max_shift, max_shift + 1)
    if shift == 0:
        return beat.copy()
    shifted = np.zeros_like(beat)
    if shift > 0:
        shifted[shift:] = beat[:-shift]
        shifted[:shift] = beat[0]  # Pad with edge value
    else:
        shifted[:shift] = beat[-shift:]
        shifted[shift:] = beat[-1]  # Pad with edge value
    return shifted


def time_stretch(beat, rate_range=(0.9, 1.1)):
    """Randomly stretch or compress the beat in time.

    Simulates heart rate variability — a beat at 60 BPM is
    morphologically wider than a beat at 100 BPM.
    """
    rate = np.random.uniform(*rate_range)
    length = beat.shape[0]
    channels = beat.shape[1] if beat.ndim > 1 else 1

    # Compute new indices
    new_len = int(length * rate)
    if new_len < 2:
        return beat.copy()

    old_indices = np.linspace(0, length - 1, new_len)
    new_indices = np.linspace(0, length - 1, length)

    if beat.ndim == 1:
        # Interpolate stretched signal back to original length
        stretched = np.interp(new_indices, np.linspace(0, length - 1, new_len),
                              np.interp(old_indices, np.arange(length), beat))
        return stretched.astype(np.float32)
    else:
        result = np.zeros_like(beat)
        for c in range(channels):
            stretched = np.interp(
                new_indices,
                np.linspace(0, length - 1, new_len),
                np.interp(old_indices, np.arange(length), beat[:, c])
            )
            result[:, c] = stretched
        return result.astype(np.float32)


def baseline_wander(beat, max_amplitude=0.1, max_freq_hz=0.5, fs=250):
    """Add simulated baseline wander.

    Low-frequency sinusoidal drift that mimics respiratory motion
    artifact. The Arduino's bandpass filter should remove most of this,
    but training with it makes the model more robust.
    """
    length = beat.shape[0]
    freq = np.random.uniform(0.1, max_freq_hz)
    amplitude = np.random.uniform(0, max_amplitude)
    phase = np.random.uniform(0, 2 * np.pi)

    t = np.arange(length, dtype=np.float32) / fs
    wander = amplitude * np.sin(2 * np.pi * freq * t + phase)

    if beat.ndim == 2:
        wander = wander[:, np.newaxis]

    return beat + wander


def random_drop(beat, max_drop_len=5, num_drops=1):
    """Randomly zero out a few consecutive samples.

    Simulates brief signal dropout that can occur with the AD8232
    when electrodes momentarily lose contact.
    """
    augmented = beat.copy()
    length = beat.shape[0]
    for _ in range(num_drops):
        drop_len = np.random.randint(1, max_drop_len + 1)
        start = np.random.randint(0, max(1, length - drop_len))
        augmented[start:start + drop_len] = 0
    return augmented


def augment_beat(beat, p=0.5):
    """Apply a random combination of augmentations to a single beat.

    Each augmentation is applied independently with probability p.
    Multiple augmentations can stack.

    Args:
        beat: numpy array of shape [128, 1] or [128]
        p: probability of applying each augmentation

    Returns:
        Augmented beat with same shape
    """
    augmented = beat.copy()

    if np.random.random() < p:
        augmented = add_gaussian_noise(augmented)

    if np.random.random() < p:
        augmented = amplitude_scale(augmented)

    if np.random.random() < p * 0.8:  # Slightly less frequent
        augmented = time_shift(augmented, max_shift=8)

    if np.random.random() < p * 0.5:  # Less frequent, more disruptive
        augmented = time_stretch(augmented)

    if np.random.random() < p * 0.3:  # Occasional
        augmented = baseline_wander(augmented)

    if np.random.random() < p * 0.2:  # Rare
        augmented = random_drop(augmented)

    return augmented


def augment_batch(X_batch, y_batch, p=0.5, minority_boost=True):
    """Augment a batch of beats.

    If minority_boost is True, minority classes (S, F, Q — classes 1, 3, 4)
    are augmented more aggressively (higher probability).
    """
    augmented = np.zeros_like(X_batch)
    minority_classes = {1, 3, 4}  # S, F, Q

    for i in range(len(X_batch)):
        if minority_boost and int(y_batch[i]) in minority_classes:
            # Double augmentation probability for minority classes
            augmented[i] = augment_beat(X_batch[i], p=min(p * 2, 0.95))
        else:
            augmented[i] = augment_beat(X_batch[i], p=p)

    return augmented, y_batch


class AugmentedDataGenerator(tf.keras.utils.Sequence):
    """Keras-compatible data generator with online augmentation.

    Applies augmentations on-the-fly each epoch, so the model
    sees different variations every time.
    """

    def __init__(self, X, y, batch_size=128, augment=True, p_augment=0.5,
                 minority_boost=True, shuffle=True):
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.augment = augment
        self.p_augment = p_augment
        self.minority_boost = minority_boost
        self.shuffle = shuffle
        self.indices = np.arange(len(X))
        if shuffle:
            np.random.shuffle(self.indices)

    def __len__(self):
        return int(np.ceil(len(self.X) / self.batch_size))

    def __getitem__(self, idx):
        batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        X_batch = self.X[batch_indices].copy()
        y_batch = self.y[batch_indices].copy()

        if self.augment:
            X_batch, y_batch = augment_batch(
                X_batch, y_batch,
                p=self.p_augment,
                minority_boost=self.minority_boost,
            )

        return X_batch, y_batch

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)


if __name__ == "__main__":
    # Quick visual test
    from dataset import build_dataset
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X_train, y_train, _, _ = build_dataset()

    # Pick a sample beat
    sample_idx = 0
    original = X_train[sample_idx]

    fig, axes = plt.subplots(4, 2, figsize=(12, 10))
    axes = axes.flatten()

    axes[0].plot(original)
    axes[0].set_title("Original")

    for i in range(1, 8):
        aug = augment_beat(original, p=0.8)
        axes[i].plot(aug)
        axes[i].set_title(f"Augmented #{i}")

    plt.tight_layout()
    plt.savefig("output/augmentation_test.png", dpi=100)
    print("Saved augmentation_test.png")
