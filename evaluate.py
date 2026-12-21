"""Evaluate a saved model; writes metrics (JSON) and plots to model_diagnostics/."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, average_precision_score,
    confusion_matrix, precision_recall_fscore_support,
)

from drone_audio import DIAGNOSTICS_DIR, SPLITS_DIR, load_split


def model_settings(model_path):
    """Settings saved by train.py, or {} for a model without them."""
    settings = Path(model_path).with_suffix('.json')
    return json.loads(settings.read_text()) if settings.exists() else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--split', help='manifest name (default: the one it was trained on)')
    parser.add_argument('--subset', choices=['valid', 'test'], default='test')
    parser.add_argument('--threshold', type=float, help='default: saved threshold, else 0.5')
    args = parser.parse_args()

    settings = model_settings(args.model)
    split = args.split or settings.get('split')
    if split is None:
        parser.error('this model has no saved settings; pass --split')
    if settings and split != settings['split']:
        print('WARNING: not the split this model was trained on, so clips may overlap '
              'with its training data.')
    threshold = args.threshold if args.threshold is not None else settings.get('threshold', 0.5)

    features, labels, _ = load_split(SPLITS_DIR / f'{split}.csv', args.subset)
    model = tf.keras.models.load_model(args.model)
    probabilities = model.predict(features, verbose=0).ravel()
    predictions = probabilities >= threshold

    matrix = confusion_matrix(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='binary', zero_division=0,
    )
    metrics = {
        'model': args.model.name,
        'split': split,
        'subset': args.subset,
        'threshold': threshold,
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'average_precision': float(average_precision_score(labels, probabilities)),
        'confusion_matrix': matrix.tolist(),
    }
    print(json.dumps(metrics, indent=2))

    DIAGNOSTICS_DIR.mkdir(exist_ok=True)
    stem = f'{args.model.stem}_{split}_{args.subset}'
    (DIAGNOSTICS_DIR / f'{stem}.json').write_text(json.dumps(metrics, indent=2) + '\n')

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay(matrix, display_labels=['unknown', 'drone']).plot(
        ax=left, cmap='Blues', colorbar=False,
    )
    left.set_title(f'Confusion matrix (threshold {threshold:.2f})')
    PrecisionRecallDisplay.from_predictions(labels, probabilities, ax=right, name=args.model.stem)
    right.set_title('Precision-recall curve')
    figure.suptitle(f'{args.model.stem}: {split} split, {args.subset} set')
    figure.tight_layout()
    figure.savefig(DIAGNOSTICS_DIR / f'{stem}.png', dpi=150)


if __name__ == '__main__':
    main()
