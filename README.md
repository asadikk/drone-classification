# Drone Audio Classification

> **A personal learning project.** I built this to practise audio classification with deep learning: turning sound into spectrograms, training a CNN, and evaluating it honestly. It is not a product or a detection system, and it is not meant for real-world use.

A small convolutional neural network that listens to one second of audio and decides whether it contains a **drone** or something else (**unknown**). It is built with TensorFlow/Keras and works on log-mel spectrograms.

On held-out recordings the final model finds 181 of 185 drone clips, with 15 false alarms among 1,393 other clips (F1 0.95).

![Confusion matrix and precision-recall curve](model_diagnostics/improved_model1_grouped_test.png)

## Setup

Developed with Python 3.12 on macOS (Apple silicon).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Getting the data

The audio is the binary part of [DroneAudioDataset](https://github.com/saraalemadi/DroneAudioDataset). It is not included here because its licence restricts redistribution. From the project folder:

```bash
git clone --depth 1 https://github.com/saraalemadi/DroneAudioDataset.git /tmp/DroneAudioDataset
cp -R /tmp/DroneAudioDataset/Binary_Drone_Audio .
```

You should then have `Binary_Drone_Audio/yes_drone` (1,332 clips) and `Binary_Drone_Audio/unknown` (10,372 clips). Everything is 16 kHz mono, and most clips are about one second long.

## Usage

**Classify audio.** Accepts `.wav` files of any length and sample rate. Longer files are scanned in overlapping one-second windows and are labelled `drone` if any window is.

```bash
python predict.py recording.wav
python predict.py recording.wav --windows   # also print each window's probability
```

**Evaluate a model.** Writes metrics and plots to `model_diagnostics/`.

```bash
python evaluate.py my_models/improved_model1.keras
python evaluate.py my_models/baseline_model1.keras --split random
```

**Train a model.** Took 10 to 25 minutes on a 10-core Mac CPU.

```bash
python train.py --name my_model
python train.py --name my_baseline --architecture baseline
```

**Rebuild the split and run the tests.** The manifests are already in `splits/`.

```bash
python make_split.py
python -m unittest discover tests
```

## How it works

1. **Audio:** convert to 16 kHz mono, then trim or zero-pad to one second.
2. **Features:** short-time Fourier transform (512-sample frames, 256-sample step), 64 mel bands from 20 Hz to 8 kHz, then a logarithm. Each clip becomes a 61 × 64 image.
3. **Model:** three convolution and max-pooling stages (32, 64, 128 filters), global average pooling and one sigmoid output.
4. **Decision:** the probability threshold is the one with the best F1 on the validation set. It is stored in a `.json` file beside the model.

Two architectures share that layout:

- `baseline` is the original network from `experiment.ipynb`, which only divides the input by 255.
- `improved` standardises the input using training statistics and adds batch normalisation and dropout.

### Splitting the data

The dataset cuts longer recordings into short clips. In the original random split, 95% of the test clips come from a recording that also has clips in the training set, and 110 test clips are exact copies of training clips.

`make_split.py` therefore assigns whole recordings to one subset and drops exact duplicates:

| `splits/grouped.csv` | Drone | Unknown |
|---|---:|---:|
| Train | 961 | 6,505 |
| Validation | 186 | 1,393 |
| Test | 185 | 1,393 |

`splits/random.csv` records the original 80/10/10 random split, so earlier results can be reproduced.

## Results

Test-set results, where "drone" is the positive class:

| Model | Split | Precision | Recall | F1 | Average precision |
|---|---|---:|---:|---:|---:|
| **`improved_model1`** | grouped | 0.923 | 0.978 | **0.950** | 0.994 |
| `baseline_grouped` | grouped | 0.785 | 0.849 | 0.816 | 0.875 |
| `improved_random` | random | 0.969 | 0.933 | 0.951 | 0.985 |
| `baseline_model1` (original) | random | 0.871 | 0.754 | 0.808 | 0.915 |

- The improved network clearly beats the baseline on both splits.
- F1 is about the same on both splits, so the overlap in the random split did not noticeably inflate it. The two test sets differ, so this is only a rough comparison. The grouped result is the one to quote.

### Limitations

- Each result is from one training run and one split. The test set has 185 drone clips from a limited number of recordings, so small differences between models are not meaningful.
- `baseline_grouped` stopped early at epoch 17, while the original baseline ran for 30 epochs, so it may be undertrained.
- The dataset covers two drone types, named Bebop and Membo, recorded indoors. Performance outdoors, at a distance or on other drones is untested.
- Some drone clips are mixed with background noise that also appears in `unknown` clips. The grouped split does not separate those pairs.
- `predict.py` flags a file if any single window crosses the threshold, so long recordings have more chances of a false alarm.
- `model_history/bmodel1_history.csv` does not match `baseline_model1.keras`: its best epoch has a validation F1 of 0.94, but the saved model scores 0.86. They appear to come from different training runs.

## What I learned

- **How the data is split matters.** A random split let clips from one recording land in both training and test, which can make a model look better than it is. Splitting by recording gives a fairer estimate.
- **Input scaling matters.** Standardising the spectrograms and adding batch normalisation raised test F1 from 0.82 to 0.95 with the same three-stage network.
- **Choose the threshold on validation data**, never the test set, and report precision and recall as well as accuracy when one class is much rarer.
- **Check your saved outputs.** A blank diagnostic plot and a training log that did not match the saved model were only caught by re-running everything.

## Project structure

```
drone_audio.py           Audio loading, features, data loading and models
make_split.py            Builds the recording-level split
train.py                 Trains a model and picks its threshold
evaluate.py              Metrics and plots
predict.py               Classifies .wav files
tests/                   Unit tests
data_manipulation.ipynb  Original random split and dataset statistics
experiment.ipynb         Original baseline experiment
splits/                  Train/validation/test manifests
my_models/               Saved models and their settings
model_history/           Per-epoch training metrics
model_diagnostics/       Evaluation metrics and plots
```

The notebooks use copies of the clips in `Datasets/`, which `data_manipulation.ipynb` creates. The scripts read `Binary_Drone_Audio/` directly and do not need that folder.

## Data licence and credits

This project uses the dataset for personal learning only, which its licence allows. The dataset is licensed for **educational and non-commercial academic research only**. Its licence prohibits military, defence, intelligence, security and weapons-related use, and commercial use, including commercial model training, needs written permission. Read the [full licence](https://github.com/saraalemadi/DroneAudioDataset/blob/master/LICENSE.md) before using the data or models trained on it.

> S. A. Al-Emadi, A. K. Al-Ali, A. Al-Ali and A. Mohamed, "Audio Based Drone Detection and Identification Using Deep Learning," *IWCMC*, 2019.

According to its authors, the "unknown" clips come from [ESC-50](https://github.com/karoldvl/ESC-50) (K. J. Piczak), [Speech Commands](https://arxiv.org/abs/1804.03209) (P. Warden) and silence they recorded. Those sources have their own licences.
