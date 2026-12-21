"""Classify .wav files of any length, one overlapping one-second window at a time."""

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from drone_audio import (
    MODELS_DIR, NUMBER_OF_SAMPLES, SAMPLE_RATE, fix_length, load_waveform, log_mel_spectrograms,
)
from evaluate import model_settings

HOP = NUMBER_OF_SAMPLES // 2


def split_windows(waveform):
    """Cut a waveform into windows; the last one is aligned to the end.

    Returns (start samples, windows). Short audio gives one padded window.
    """
    last_start = max(len(waveform) - NUMBER_OF_SAMPLES, 0)
    starts = list(range(0, last_start, HOP)) + [last_start]
    return starts, np.stack([fix_length(waveform[start:]) for start in starts])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='+', type=Path)
    parser.add_argument('--model', type=Path, default=MODELS_DIR / 'improved_model1.keras')
    parser.add_argument('--threshold', type=float, help='default: saved threshold, else 0.5')
    parser.add_argument('--windows', action='store_true', help='also print every window')
    args = parser.parse_args()

    threshold = args.threshold
    if threshold is None:
        threshold = model_settings(args.model).get('threshold', 0.5)
    model = tf.keras.models.load_model(args.model)

    for path in args.files:
        starts, windows = split_windows(load_waveform(path))
        probabilities = model.predict(log_mel_spectrograms(windows), verbose=0).ravel()
        label = 'drone' if probabilities.max() >= threshold else 'unknown'
        hits = int((probabilities >= threshold).sum())
        print(f'{path}: {label} (max probability {probabilities.max():.3f}, '
              f'{hits}/{len(windows)} windows)')
        if args.windows:
            for start, probability in zip(starts, probabilities):
                print(f'  {start / SAMPLE_RATE:7.2f}s  {probability:.3f}')


if __name__ == '__main__':
    main()
