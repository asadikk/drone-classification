"""Create a train/valid/test manifest that keeps related clips in one subset.

The dataset cuts longer recordings into one-second clips. Splitting clips at
random puts pieces of one recording in both train and test, which can inflate the
test score. Here whole recordings are assigned to a subset, and exact duplicate
files are dropped.
"""

import argparse
import csv
import hashlib
import random
import re
import wave
from collections import defaultdict
from pathlib import Path

from drone_audio import RAW_DATA_DIR, SPLITS_DIR

CLASS_DIRS = {'yes_drone': 1, 'unknown': 0}
MINIMUM_LENGTH = 0.55
FRACTIONS = {'train': 0.70, 'valid': 0.15, 'test': 0.15}


def recording_of(file_name):
    """Map a clip name to (kind, recording). Clips of one recording share both."""
    stem = Path(file_name).stem

    # mixed_7-bebop_* and mixed_membo_7-membo_* use the same background noise.
    if match := re.match(r'mixed_(?:membo_)?(\d+)-', stem):
        return 'mixed', f'mixed_{match[1]}'
    if stem.startswith('extra_membo'):
        return 'extra_membo', 'extra_membo'
    if match := re.match(r'(.+)-(bebop|membo)_\d+_$', stem):
        return match[2], match[1]
    # ESC-50 names are <fold>-<source id>-<take>-<class and clip number>.
    if match := re.match(r'\d-(\d+)-[A-Z]-', stem):
        return 'unknown', f'esc50_{match[1]}'
    # Names such as white_noise3 or silence12: one source per prefix.
    return 'unknown', re.sub(r'\d+$', '', stem)


def duration(path):
    with wave.open(str(path), 'rb') as file:
        return file.getnframes() / file.getframerate()


def assign_subsets(recordings, rng):
    """Assign {recording: clips} to subsets, filling valid and test to their quota."""
    names = sorted(recordings)
    if len(names) < 3:
        return {name: 'train' for name in names}

    rng.shuffle(names)
    total = sum(len(clips) for clips in recordings.values())
    assignment = {}
    for subset in ('valid', 'test'):
        remaining = total * FRACTIONS[subset]
        for name in names:
            size = len(recordings[name])
            if name not in assignment and size <= remaining:
                assignment[name] = subset
                remaining -= size
    return {name: assignment.get(name, 'train') for name in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, default=RAW_DATA_DIR)
    parser.add_argument('--output', type=Path, default=SPLITS_DIR / 'grouped.csv')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    kinds = defaultdict(lambda: defaultdict(list))
    seen, dropped = set(), 0
    for class_dir, label in CLASS_DIRS.items():
        for path in sorted((args.raw_dir / class_dir).glob('*.wav')):
            digest = hashlib.md5(path.read_bytes()).hexdigest()
            if digest in seen or duration(path) < MINIMUM_LENGTH:
                dropped += 1
                continue
            seen.add(digest)
            kind, recording = recording_of(path.name)
            kinds[kind][recording].append((f'{class_dir}/{path.name}', label))

    if not kinds:
        parser.error(f'no .wav files found in {args.raw_dir}')

    rng = random.Random(args.seed)
    rows = []
    for kind in sorted(kinds):
        for recording, subset in assign_subsets(kinds[kind], rng).items():
            rows += [(file, label, subset, recording) for file, label in kinds[kind][recording]]

    args.output.parent.mkdir(exist_ok=True)
    with open(args.output, 'w', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(['file', 'label', 'subset', 'recording'])
        writer.writerows(sorted(rows))

    print(f'Wrote {args.output} ({len(rows)} clips, {dropped} short or duplicate clips dropped)')
    for subset in FRACTIONS:
        drone = sum(row[1] for row in rows if row[2] == subset)
        total = sum(row[2] == subset for row in rows)
        print(f'  {subset}: {drone} drone, {total - drone} unknown')


if __name__ == '__main__':
    main()
