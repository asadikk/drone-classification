"""Run with: python -m unittest discover tests"""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from drone_audio import (
    INPUT_SHAPE, NUMBER_OF_SAMPLES, SPLITS_DIR, fix_length, load_waveform, log_mel_spectrograms,
)
from make_split import recording_of
from predict import split_windows


class AudioTests(unittest.TestCase):
    def test_fix_length_pads_and_trims(self):
        for length in (10, NUMBER_OF_SAMPLES, NUMBER_OF_SAMPLES + 10):
            fixed = fix_length(np.ones(length, np.float32))
            self.assertEqual(len(fixed), NUMBER_OF_SAMPLES)
            self.assertEqual(fixed.sum(), min(length, NUMBER_OF_SAMPLES))

    def test_load_waveform_resamples_stereo(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'tone.wav'
            tone = np.sin(2 * np.pi * 440 * np.arange(44_100) / 44_100)
            stereo = (np.stack([tone, tone], axis=1) * 16_000).astype(np.int16)
            wavfile.write(path, 44_100, stereo)
            waveform = load_waveform(path)
        self.assertEqual(waveform.shape, (NUMBER_OF_SAMPLES,))
        self.assertAlmostEqual(float(np.abs(waveform[1000:-1000]).max()), 16_000 / 32_768, places=2)

    def test_feature_shape_matches_model_input(self):
        features = log_mel_spectrograms(np.zeros((2, NUMBER_OF_SAMPLES), np.float32))
        self.assertEqual(features.shape, (2, *INPUT_SHAPE))
        self.assertTrue(np.isfinite(features).all())

    def test_windows_cover_the_whole_file(self):
        self.assertEqual(split_windows(np.zeros(100))[0], [0])
        self.assertEqual(split_windows(np.zeros(16_000))[0], [0])
        self.assertEqual(split_windows(np.zeros(20_000))[0], [0, 4_000])
        self.assertEqual(split_windows(np.zeros(32_000))[0], [0, 8_000, 16_000])


class SplitTests(unittest.TestCase):
    def test_related_clips_share_a_recording(self):
        related = [
            ('mixed_7-bebop_000_.wav', 'mixed_membo_7-membo_003_.wav'),
            ('B_S2_D1_067-bebop_000_.wav', 'B_S2_D1_067-bebop_004_.wav'),
            ('1-100032-A-00.wav', '1-100032-B-04.wav'),
            ('white_noise1.wav', 'white_noise12.wav'),
        ]
        for first, second in related:
            self.assertEqual(recording_of(first), recording_of(second))
        self.assertNotEqual(recording_of('mixed_7-bebop_000_.wav'),
                            recording_of('mixed_17-bebop_000_.wav'))

    def test_grouped_manifest_has_no_shared_recordings(self):
        subsets = {}
        with open(SPLITS_DIR / 'grouped.csv', newline='') as file:
            for row in csv.DictReader(file):
                key = recording_of(row['file'])
                self.assertEqual(subsets.setdefault(key, row['subset']), row['subset'])
        self.assertEqual(set(subsets.values()), {'train', 'valid', 'test'})


if __name__ == '__main__':
    unittest.main()
