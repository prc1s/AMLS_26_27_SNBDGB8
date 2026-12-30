# AMLS 26/27 Assignment

Classifies BreastMNIST ultrasound images as malignant (0) or normal/benign (1). Model A is a fine-tuned torchvision ResNet50 (`IMAGENET1K_V2` weights, downloaded automatically). Model B is a small CNN trained from scratch.

## How to run

Needs Python 3.14.

```
uv sync
uv run python main.py
```

Packages: numpy, scikit-learn, matplotlib, medmnist, torch, torchvision.

Put `breastmnist.npz` in `Datasets/`. If it is missing, it gets downloaded.

This trains both final models, tests them and plots their F1 scores. The other experiments are off by default. To run one, pass its flag in `main.py`, e.g. `runA(run_augmentation_analysis=True)`. The flags are listed in each `pipeline.py`.

Results are saved in `Code/A/models`, `Code/B/models` and the `figures` folders.

## Files

- `main.py`: runs A, then B, then compares them
- `requirements.txt`, `pyproject.toml`, `uv.lock`, `.python-version`: packages and Python version
- `Datasets/`: empty, the dataset goes here

**`Code/` (shared)**
- `data_ingestion.py`: loads the train, validation and test sets
- `augmentation.py`: random flips and rotations
- `logger.py`: logging setup
- `main_config.py`: where the comparison plot is saved
- `utils.py`: picks GPU or CPU

**`Code/A/` and `Code/B/`**
- `config.py`: settings
- `data_prep.py`: prepares images and makes batches
- `pipeline.py`: runs the model's experiments and final training
- `reduced_training_data_results.py`: plots F1 against training set size
- `notebooks/`: early exploration, not needed to run the code

**Only in `Code/A/`**
- `model_trainer.py`: loads, fine-tunes and tests ResNet50
- `early_stopping_analysis.py`: plots validation loss to choose the patience
- `hyperparameter_tunning_results_analysis.py`: plots the layer and learning rate search

**Only in `Code/B/`**
- `models.py`: the two CNN versions (v1 is the final one)
- `trainer.py`: trains and tests the CNN
- `hyperparameter_tunning_analysis.py`: plots the learning rate and dropout search
