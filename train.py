"""Train a drone / unknown classifier on one of the split manifests."""

import argparse
import json

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import precision_recall_curve

from drone_audio import HISTORY_DIR, MODELS_DIR, SPLITS_DIR, build_model, load_split


def best_f1_threshold(labels, probabilities):
    """Return the decision threshold with the highest F1 score."""
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[f1[:-1].argmax()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True, help='name for the saved model')
    parser.add_argument('--architecture', choices=['baseline', 'improved'], default='improved')
    parser.add_argument('--split', default='grouped', help='manifest name in splits/')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    model_path = MODELS_DIR / f'{args.name}.keras'
    if model_path.exists():
        parser.error(f'{model_path} already exists; choose another --name or delete it')

    tf.keras.utils.set_random_seed(args.seed)
    manifest = SPLITS_DIR / f'{args.split}.csv'
    x_train, y_train, _ = load_split(manifest, 'train')
    x_valid, y_valid, _ = load_split(manifest, 'valid')

    model = build_model(args.architecture, x_train)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss='binary_crossentropy',
        metrics=[
            tf.keras.metrics.AUC(curve='PR', name='pr_auc'),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall'),
        ],
    )
    model.summary()

    history = model.fit(
        x_train, y_train,
        validation_data=(x_valid, y_valid),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=10, restore_best_weights=True,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4),
        ],
        verbose=2,
    )

    # The threshold is chosen on validation data so the test set stays untouched.
    threshold = best_f1_threshold(y_valid, model.predict(x_valid, verbose=0).ravel())

    MODELS_DIR.mkdir(exist_ok=True)
    HISTORY_DIR.mkdir(exist_ok=True)
    model.save(model_path)
    model_path.with_suffix('.json').write_text(json.dumps({
        'architecture': args.architecture,
        'split': args.split,
        'seed': args.seed,
        'threshold': threshold,
    }, indent=2) + '\n')

    history_df = pd.DataFrame(history.history)
    history_df.index = pd.RangeIndex(1, len(history_df) + 1, name='Epochs')
    history_df.to_csv(HISTORY_DIR / f'{args.name}_history.csv')

    print(f'Saved {model_path} (threshold {threshold:.3f})')


if __name__ == '__main__':
    main()
