# Seizure Detection

Deep learning framework for automated seizure detection from intracranial EEG (iEEG) recordings, using a leave-one-patient-out (LOPO) cross-validation scheme across multiple clinical datasets.

## Models

| Model | Description |
|-------|-------------|
| `cnn` | CNN with CBAM (channel + spatial attention) and channel shuffling |
| `cnn_hw` | Hardware-aware variant with group compression and optional gating |
| `eegnet` | EEGNet — lightweight depthwise separable CNN baseline |

## Datasets

| Dataset | Patients | Notes |
|---------|----------|-------|
| SWEC Short-term | 16 | Pre-windowed `.npy` files, 256 Hz |
| SWEC Long-term | 13 | Pre-windowed `.npy` files |
| Mayo Clinic | — | 1-channel, 2500 Hz |
| FNUSA | — | 1-channel, 2500 Hz |

## Project Structure

```
seizure_detection/
├── configs/            # Hydra configs (training, datasets, models)
├── datasets/           # PyTorch Dataset classes + dataloader builder
├── models/             # EEGNet, CNN, CNN_HW model definitions
├── utils/              # Metrics, I/O, artifact generation & removal
├── main.py             # Training + evaluation entry point
├── run.py              # Parallel LOPO experiment runner
├── generate_artifact.py
└── remove_artifact.py
```

## Setup

```bash
pip install torch numpy scipy hydra-core omegaconf tqdm joblib
```

Place datasets under `data/` following the expected structure per dataset config in `configs/dataset/`.

## Usage

**Single experiment:**
```bash
python main.py dataset=swec_shortterm model=cnn experiment_id=1
```

**Full LOPO cross-validation (parallel):**
```bash
python run.py
```

**Override config values:**
```bash
python main.py training.epochs=50 training.learning_rate=1e-4 model=eegnet
```

## Artifact Pipeline

Simulate and remove DBS/stimulation artifacts from iEEG windows:

```bash
python generate_artifact.py   # adds synthetic artifacts to ictal windows
python remove_artifact.py     # removes artifacts using PASTd subspace tracking
```

## Configuration

All config is managed via [Hydra](https://hydra.cc). Key options in `configs/config.yaml`:

| Key | Default | Description |
|-----|---------|-------------|
| `training.epochs` | 1 | Number of training epochs |
| `training.batch_size` | 64 | Batch size |
| `training.learning_rate` | 4e-4 | Adam learning rate |
| `device` | `cuda` | Device (`cuda` or `cpu`) |
| `experiment_id` | 1 | Patient fold to use as test set |
| `checkpoint.enabled` | `true` | Save best model checkpoint |
| `checkpoint.load` | `true` | Load from checkpoint if available |
