"""
Configuration module for Brain Tumor Detection using Xception.
Defines paths, hyperparameters, target classes, and dataset split ratios.
"""

from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "validation"
TEST_DIR = DATASET_DIR / "test"

MODEL_DIR = PROJECT_ROOT / "model"
MODEL_PATH = MODEL_DIR / "brain_tumor_model.keras"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
ACCURACY_PLOT_PATH = OUTPUTS_DIR / "accuracy.png"
LOSS_PLOT_PATH = OUTPUTS_DIR / "loss.png"
CONFUSION_MATRIX_PATH = OUTPUTS_DIR / "confusion_matrix.png"
METRICS_JSON_PATH = OUTPUTS_DIR / "metrics.json"

SAMPLE_IMAGES_DIR = PROJECT_ROOT / "sample_images"

# Target Classes as specified in Project PPT
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_LABELS = {
    "glioma": "Glioma Tumor",
    "meningioma": "Meningioma Tumor",
    "notumor": "No Tumor (Healthy)",
    "pituitary": "Pituitary Tumor"
}

# Model & Training Hyperparameters (Aligned with Xception architecture)
IMAGE_HEIGHT = 299
IMAGE_WIDTH = 299
IMAGE_SIZE = (IMAGE_HEIGHT, IMAGE_WIDTH)
CHANNELS = 3
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-4
RANDOM_STATE = 42

# Dataset Split Ratios (PPT: 70% Train, 10% Validation, 20% Test)
SPLIT_RATIOS = {
    "train": 0.70,
    "val": 0.10,
    "test": 0.20
}
