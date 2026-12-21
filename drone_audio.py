"""Shared audio loading, feature extraction, data loading and models."""

import csv
import math
from pathlib import Path

import numpy as np
import tensorflow as tf
from scipy.io import wavfile
from scipy.signal import resample_poly

PROJECT_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = PROJECT_DIR / 'Binary_Drone_Audio'
SPLITS_DIR = PROJECT_DIR / 'splits'
MODELS_DIR = PROJECT_DIR / 'my_models'
HISTORY_DIR = PROJECT_DIR / 'model_history'
DIAGNOSTICS_DIR = PROJECT_DIR / 'model_diagnostics'

SAMPLE_RATE = 16_000
NUMBER_OF_SAMPLES = SAMPLE_RATE  # one-second clips
FRAME_LENGTH = 512
FRAME_STEP = 256
NUM_MEL_BINS = 64
LOWER_EDGE_HERTZ = 20
UPPER_EDGE_HERTZ = SAMPLE_RATE / 2
INPUT_SHAPE = (1 + (NUMBER_OF_SAMPLES - FRAME_LENGTH) // FRAME_STEP, NUM_MEL_BINS, 1)


def load_waveform(path):
    """Read a .wav file as mono float32 in [-1, 1] at SAMPLE_RATE."""
    sample_rate, audio = wavfile.read(path)

    if audio.dtype == np.uint8:
        audio = (audio.astype(np.float32) - 128) / 128
    elif np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype(np.float32) / (np.iinfo(audio.dtype).max + 1)
    else:
        audio = audio.astype(np.float32)

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if sample_rate != SAMPLE_RATE:
        divisor = math.gcd(SAMPLE_RATE, sample_rate)
        audio = resample_poly(audio, SAMPLE_RATE // divisor, sample_rate // divisor)

    return audio.astype(np.float32)


def fix_length(waveform):
    """Trim or zero-pad a waveform to exactly NUMBER_OF_SAMPLES."""
    waveform = waveform[:NUMBER_OF_SAMPLES]
    return np.pad(waveform, (0, NUMBER_OF_SAMPLES - len(waveform)))


def log_mel_spectrograms(waveforms, batch_size=512):
    """Convert (n, NUMBER_OF_SAMPLES) waveforms to (n, *INPUT_SHAPE) features."""
    mel_filter_bank = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins=NUM_MEL_BINS,
        num_spectrogram_bins=FRAME_LENGTH // 2 + 1,
        sample_rate=SAMPLE_RATE,
        lower_edge_hertz=LOWER_EDGE_HERTZ,
        upper_edge_hertz=UPPER_EDGE_HERTZ,
    )

    batches = []
    for start in range(0, len(waveforms), batch_size):
        stft = tf.signal.stft(
            waveforms[start:start + batch_size],
            frame_length=FRAME_LENGTH,
            frame_step=FRAME_STEP,
        )
        mel = tf.matmul(tf.abs(stft), mel_filter_bank)
        batches.append(tf.math.log(mel + 1e-8)[..., tf.newaxis].numpy())

    return np.concatenate(batches)


def load_split(manifest, subset, raw_dir=RAW_DATA_DIR):
    """Load one subset ('train', 'valid' or 'test') listed in a split manifest.

    Returns (features, labels, relative file paths); label 1 means drone.
    """
    with open(manifest, newline='') as file:
        rows = [row for row in csv.DictReader(file) if row['subset'] == subset]

    if not rows:
        raise ValueError(f'No rows for subset {subset!r} in {manifest}')

    if not (Path(raw_dir) / rows[0]['file']).exists():
        raise FileNotFoundError(
            f'{raw_dir} does not contain the dataset. See "Getting the data" in README.md.'
        )

    waveforms = np.stack([
        fix_length(load_waveform(Path(raw_dir) / row['file'])) for row in rows
    ])
    labels = np.array([int(row['label']) for row in rows], dtype=np.float32)

    return log_mel_spectrograms(waveforms), labels, [row['file'] for row in rows]


def build_model(architecture, train_features=None):
    """Build an uncompiled classifier.

    'baseline' is the CNN from experiment.ipynb. 'improved' has the same three
    convolution stages, but standardises the input using training statistics
    and adds batch normalisation and dropout.
    """
    layers = tf.keras.layers

    if architecture == 'baseline':
        stack = [layers.Rescaling(1.0 / 255)]
        for filters in (32, 64, 128):
            stack += [
                layers.Conv2D(filters, 3, padding='same', activation='relu'),
                layers.MaxPooling2D(),
            ]
        stack += [layers.GlobalAveragePooling2D()]

    elif architecture == 'improved':
        normalization = layers.Normalization(axis=None)
        normalization.adapt(train_features)
        stack = [normalization]
        for filters in (32, 64, 128):
            stack += [
                layers.Conv2D(filters, 3, padding='same', use_bias=False),
                layers.BatchNormalization(),
                layers.ReLU(),
                layers.MaxPooling2D(),
            ]
        stack += [layers.GlobalAveragePooling2D(), layers.Dropout(0.3)]

    else:
        raise ValueError(f'Unknown architecture: {architecture!r}')

    return tf.keras.Sequential([
        layers.Input(shape=INPUT_SHAPE),
        *stack,
        layers.Dense(1, activation='sigmoid'),
    ])
