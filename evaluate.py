"""
Evaluation script for Brain Tumor Detection model.
Computes test metrics, confusion matrix, precision, recall, and F1-score.
"""

import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.xception import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

import config
from utils.visualization import plot_confusion_matrix


def evaluate_model(model_path: Path = config.MODEL_PATH, test_dir: Path = config.TEST_DIR):
    """
    Evaluates the model on the test dataset and saves evaluation artifacts.
    """
    print("=" * 60)
    print("  MODEL EVALUATION ON INDEPENDENT TEST SET")
    print("=" * 60)

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at: {model_path}")
    if not test_dir.exists() or len(list(test_dir.glob("*/*.*"))) == 0:
        raise FileNotFoundError(f"Test directory is empty or missing: {test_dir}")

    print(f"[INFO] Loading model from {model_path}...")
    model = tf.keras.models.load_model(str(model_path))

    test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    test_gen = test_datagen.flow_from_directory(
        directory=str(test_dir),
        target_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        classes=config.CLASSES,
        shuffle=False
    )

    print(f"[INFO] Evaluating {test_gen.samples} test samples across {len(config.CLASSES)} classes...")
    test_loss, test_accuracy = model.evaluate(test_gen, verbose=1)

    print(f"\n[RESULT] Test Loss:     {test_loss:.4f}")
    print(f"[RESULT] Test Accuracy: {test_accuracy * 100:.2f}%\n")

    test_gen.reset()
    y_pred_probs = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = test_gen.classes

    # Classification Report
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=config.CLASSES,
        output_dict=True
    )
    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=config.CLASSES))

    # Confusion Matrix
    print(f"[INFO] Generating confusion matrix plot at {config.CONFUSION_MATRIX_PATH}...")
    plot_confusion_matrix(y_true, y_pred, class_names=config.CLASSES)

    # Save metrics JSON
    metrics_summary = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "precision_macro": float(report_dict["macro avg"]["precision"]),
        "recall_macro": float(report_dict["macro avg"]["recall"]),
        "f1_macro": float(report_dict["macro avg"]["f1-score"]),
        "class_report": report_dict
    }

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.METRICS_JSON_PATH, "w") as f:
        json.dump(metrics_summary, f, indent=4)

    print(f"[SUCCESS] Metrics successfully saved to {config.METRICS_JSON_PATH}")
    return metrics_summary


if __name__ == "__main__":
    evaluate_model()
