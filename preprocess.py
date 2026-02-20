"""ECG signal preprocessing: filtering, resampling, beat segmentation."""

import numpy as np
import wfdb
from scipy.signal import butter, filtfilt, iirnotch, resample

from config import (
    DATA_DIR, FS_ORIGINAL, FS_TARGET, BEAT_WINDOW,
    BEAT_BEFORE_R, BEAT_AFTER_R,
    BANDPASS_LOW, BANDPASS_HIGH, BANDPASS_ORDER,
    NOTCH_FREQ, NOTCH_Q,
)
from aami_mapping import symbol_to_aami


def load_record(record_id):
    """Load a single MIT-BIH record (MLII lead) and its annotations."""
    path = f"{DATA_DIR}/{record_id}"
    record = wfdb.rdrecord(path, channels=[0])
    signal = record.p_signal[:, 0].astype(np.float64)

    annotation = wfdb.rdann(path, "atr")
    rpeak_samples = annotation.sample
    rpeak_symbols = annotation.symbol

    return signal, rpeak_samples, rpeak_symbols


def bandpass_filter(signal, fs, low=BANDPASS_LOW, high=BANDPASS_HIGH, order=BANDPASS_ORDER):
    """Apply zero-phase Butterworth bandpass filter."""
    nyq = fs / 2.0
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, signal)


def notch_filter(signal, fs, freq=NOTCH_FREQ, q=NOTCH_Q):
    """Apply zero-phase notch filter at mains frequency."""
    b, a = iirnotch(freq, q, fs)
    return filtfilt(b, a, signal)


def resample_signal(signal, rpeak_samples, fs_from, fs_to):
    """Resample signal and adjust R-peak indices."""
    ratio = fs_to / fs_from
    num_samples_new = int(len(signal) * ratio)
    signal_resampled = resample(signal, num_samples_new)
    rpeak_resampled = np.round(rpeak_samples * ratio).astype(int)
    return signal_resampled, rpeak_resampled


def segment_beats(signal, rpeak_samples, rpeak_symbols, before=BEAT_BEFORE_R, after=BEAT_AFTER_R):
    """Extract fixed-window beat segments around R-peaks.

    Returns:
        beats: np.ndarray of shape [N, BEAT_WINDOW]
        labels: np.ndarray of shape [N] with AAMI class indices
    """
    total_len = before + after  # should equal BEAT_WINDOW
    beats = []
    labels = []

    for i, (sample, symbol) in enumerate(zip(rpeak_samples, rpeak_symbols)):
        aami_class = symbol_to_aami(symbol)
        if aami_class < 0:
            continue

        start = sample - before
        end = sample + after

        if start < 0 or end > len(signal):
            continue

        beat = signal[start:end]
        if len(beat) != total_len:
            continue

        beats.append(beat)
        labels.append(aami_class)

    return np.array(beats, dtype=np.float32), np.array(labels, dtype=np.int32)


def normalize_beats(beats):
    """Z-score normalize each beat independently."""
    means = beats.mean(axis=1, keepdims=True)
    stds = beats.std(axis=1, keepdims=True)
    stds = np.where(stds < 1e-8, 1.0, stds)
    return (beats - means) / stds


def process_record(record_id):
    """Full preprocessing pipeline for a single record.

    Returns:
        beats: np.ndarray [N, 128] normalized beat segments
        labels: np.ndarray [N] AAMI class indices
    """
    signal, rpeak_samples, rpeak_symbols = load_record(record_id)

    # Filter at original sampling rate
    signal = bandpass_filter(signal, FS_ORIGINAL)
    signal = notch_filter(signal, FS_ORIGINAL)

    # Resample 360 Hz -> 250 Hz
    signal, rpeak_samples = resample_signal(signal, rpeak_samples, FS_ORIGINAL, FS_TARGET)

    # Segment beats
    beats, labels = segment_beats(signal, rpeak_samples, rpeak_symbols)

    # Normalize
    beats = normalize_beats(beats)

    return beats, labels


def process_records(record_ids):
    """Process multiple records and concatenate results."""
    all_beats = []
    all_labels = []

    for rid in record_ids:
        print(f"  Processing record {rid}...")
        beats, labels = process_record(rid)
        all_beats.append(beats)
        all_labels.append(labels)
        print(f"    -> {len(labels)} beats extracted")

    return np.concatenate(all_beats), np.concatenate(all_labels)


if __name__ == "__main__":
    from config import DS1_RECORDS
    beats, labels = process_record(DS1_RECORDS[0])
    print(f"Record {DS1_RECORDS[0]}: {beats.shape[0]} beats, shape={beats.shape}")
    unique, counts = np.unique(labels, return_counts=True)
    for u, c in zip(unique, counts):
        from config import CLASS_NAMES
        print(f"  {CLASS_NAMES[u]}: {c}")
