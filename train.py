"""
Training pipeline for Brain Tumor Detection using Xception Transfer Learning.

Implements:
- Xception backbone with depthwise separable convolutions
- Fine-tuned top classification head
- Preprocessing & data augmentation
- Training & validation callbacks (ModelCheckpoint, EarlyStopping, ReduceLROnPlateau)
- Model saving to .keras format
- Automatic generation of accuracy/loss curves and evaluation metrics
"""

import os
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.xception import Xception, preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

import config
from utils.visualization import plot_training_history, plot_confusion_matrix


def build_xception_model(
    num_classes: int = len(config.CLASSES),
    input_shape: tuple = (config.IMAGE_HEIGHT, config.IMAGE_WIDTH, config.CHANNELS),
    learning_rate: float = config.LEARNING_RATE
) -> Model:
    """
    Constructs the Xception transfer learning model.
    Prioritizes loading offline weights if available in model/ directory.
    """
    inputs = Input(shape=input_shape)
    
    # Check for offline weights file
    local_weights = config.MODEL_DIR / "xception_weights_notop.h5"
    if local_weights.exists():
        print(f"[INFO] Initializing Xception from local offline weights: {local_weights.name}")
        base_model = Xception(
            weights=None,
            include_top=False,
            input_tensor=inputs
        )
        base_model.load_weights(str(local_weights))
    else:
        print("[INFO] Loading Xception weights from default keras cache / online...")
        base_model = Xception(
            weights="imagenet",
            include_top=False,
            input_tensor=inputs
        )
    
    # Freeze base model layers initially for transfer learning stability
    base_model.trainable = False

    # Classification Head
    x = base_model.output
    x = GlobalAveragePooling2D(name="avg_pool")(x)
    x = BatchNormalization(name="batch_norm")(x)
    x = Dense(256, activation="relu", name="dense_256")(x)
    x = Dropout(0.4, name="dropout_head")(x)
    outputs = Dense(num_classes, activation="softmax", name="predictions")(x)

    model = Model(inputs=inputs, outputs=outputs, name="BrainTumor_Xception")

    optimizer = Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    return model


def create_data_generators():
    """
    Builds robust train, validation, and test data generators with augmentation.
    """
    # Training generator with medical-grade augmentation
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode="nearest"
    )

    # Validation and test generators without spatial alteration
    val_test_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input
    )

    train_generator = train_datagen.flow_from_directory(
        directory=str(config.TRAIN_DIR),
        target_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        classes=config.CLASSES,
        shuffle=True,
        seed=config.RANDOM_STATE
    )

    val_generator = val_test_datagen.flow_from_directory(
        directory=str(config.VAL_DIR),
        target_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        classes=config.CLASSES,
        shuffle=False,
        seed=config.RANDOM_STATE
    )

    test_generator = val_test_datagen.flow_from_directory(
        directory=str(config.TEST_DIR),
        target_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        classes=config.CLASSES,
        shuffle=False
    )

    return train_generator, val_generator, test_generator


def train(epochs: int = config.EPOCHS):
    """
    Executes full training and validation pipeline, saving outputs and metrics.
    """
    print("=" * 60)
    print("  BRAIN TUMOR DETECTION USING XCEPTION — TRAINING PIPELINE")
    print("=" * 60)

    # Check dataset existence
    for split_dir, name in [(config.TRAIN_DIR, "Training"), (config.VAL_DIR, "Validation"), (config.TEST_DIR, "Testing")]:
        if not split_dir.exists() or len(list(split_dir.glob("*/*.*"))) == 0:
            raise FileNotFoundError(
                f"{name} dataset directory is empty or missing: {split_dir}\n"
                f"Please ensure images are placed in dataset/{name.lower()}/"
            )

    train_gen, val_gen, test_gen = create_data_generators()

    print(f"\n[INFO] Classes detected: {list(train_gen.class_indices.keys())}")
    print(f"[INFO] Training samples: {train_gen.samples}")
    print(f"[INFO] Validation samples: {val_gen.samples}")
    print(f"[INFO] Testing samples: {test_gen.samples}")

    model = build_xception_model()
    model.summary()

    # Callbacks
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    callbacks = [
        ModelCheckpoint(
            filepath=str(config.MODEL_PATH),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1
        )
    ]

    print(f"\n[INFO] Starting training for {epochs} epochs...")
    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks
    )

    # Plot accuracy and loss curves
    print("\n[INFO] Generating training curves (accuracy & loss)...")
    plot_training_history(history.history, save_dir=config.OUTPUTS_DIR)

    # Evaluate on test set
    print("\n[INFO] Evaluating model on unseen test set...")
    best_model = tf.keras.models.load_model(str(config.MODEL_PATH))
    test_loss, test_accuracy = best_model.evaluate(test_gen, verbose=1)

    print(f"\n[RESULT] Test Loss: {test_loss:.4f}")
    print(f"[RESULT] Test Accuracy: {test_accuracy * 100:.2f}%")

    # Predictions for confusion matrix & classification report
    test_gen.reset()
    y_pred_probs = best_model.predict(test_gen, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = test_gen.classes

    from sklearn.metrics import classification_report
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=config.CLASSES,
        output_dict=True
    )
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=config.CLASSES))

    # Save Confusion Matrix Plot
    plot_confusion_matrix(y_true, y_pred, class_names=config.CLASSES)

    # Save metrics JSON for the Streamlit dashboard
    metrics_summary = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "precision_macro": float(report_dict["macro avg"]["precision"]),
        "recall_macro": float(report_dict["macro avg"]["recall"]),
        "f1_macro": float(report_dict["macro avg"]["f1-score"]),
        "class_report": report_dict,
        "history": {
            k: [float(x) for x in v] for k, v in history.history.items()
        }
    }

    with open(config.METRICS_JSON_PATH, "w") as f:
        json.dump(metrics_summary, f, indent=4)

    print(f"\n[SUCCESS] Model saved to: {config.MODEL_PATH}")
    print(f"[SUCCESS] Metrics and plots saved to: {config.OUTPUTS_DIR}")
    return best_model, metrics_summary


if __name__ == "__main__":
    train()
