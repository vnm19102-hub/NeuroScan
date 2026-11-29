"""
Standalone Prediction Engine for Brain Tumor Detection.
Performs offline inference on a single MRI image using the trained Xception model.
"""

import sys
import argparse
from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np
import tensorflow as tf

import config
from utils.preprocessing import preprocess_image_for_model
from utils.gradcam import generate_gradcam_heatmap, overlay_gradcam
import cv2
from PIL import Image


class BrainTumorClassifier:
    """
    Offline inference engine for Brain Tumor MRI classification.
    """

    def __init__(self, model_path: Path = config.MODEL_PATH):
        self.model_path = Path(model_path)
        self.model = None
        self._load_model()

    def _load_model(self):
        """Loads trained Keras model from local storage."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at: {self.model_path}\n"
                f"Please run 'python train.py' first or place your .keras model in the model/ directory."
            )
        print(f"[INFO] Loading model from {self.model_path}...")
        self.model = tf.keras.models.load_model(str(self.model_path))
        print("[INFO] Model loaded successfully.")

    def predict(
        self,
        image_input,
        generate_cam: bool = True
    ) -> Dict[str, Any]:
        """
        Runs inference on an MRI scan.

        Args:
            image_input: File path, PIL Image, or numpy array.
            generate_cam: Whether to compute Grad-CAM heatmap.

        Returns:
            Dictionary containing:
            - predicted_class: string (e.g. 'glioma')
            - label: human-readable string (e.g. 'Glioma Tumor')
            - confidence: float percentage (e.g. 98.45)
            - probabilities: dict of class -> confidence float
            - gradcam_overlay: numpy RGB array (if generate_cam=True)
        """
        # Preprocess input for model
        input_tensor = preprocess_image_for_model(image_input)

        # Execute prediction
        preds = self.model.predict(input_tensor, verbose=0)[0]
        pred_idx = int(np.argmax(preds))
        confidence = float(preds[pred_idx]) * 100.0

        predicted_class = config.CLASSES[pred_idx]
        display_label = config.CLASS_LABELS.get(predicted_class, predicted_class)

        all_probs = {
            cls_name: float(preds[i])
            for i, cls_name in enumerate(config.CLASSES)
        }

        result = {
            "predicted_class": predicted_class,
            "label": display_label,
            "confidence": confidence,
            "probabilities": all_probs,
            "gradcam_overlay": None
        }

        if generate_cam:
            try:
                # Read original image for visual overlay
                if isinstance(image_input, (str, Path)):
                    orig_bgr = cv2.imread(str(image_input))
                    orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
                elif isinstance(image_input, Image.Image):
                    orig_rgb = np.array(image_input.convert("RGB"))
                elif isinstance(image_input, np.ndarray):
                    orig_rgb = image_input.copy()
                else:
                    orig_rgb = None

                if orig_rgb is not None:
                    orig_rgb_resized = cv2.resize(orig_rgb, (config.IMAGE_WIDTH, config.IMAGE_HEIGHT))
                    heatmap = generate_gradcam_heatmap(self.model, input_tensor, target_class_idx=pred_idx)
                    overlay = overlay_gradcam(orig_rgb_resized, heatmap)
                    result["gradcam_overlay"] = overlay
            except Exception as e:
                print(f"[WARNING] Grad-CAM generation skipped: {e}")

        return result


def main():
    parser = argparse.ArgumentParser(description="Predict brain tumor type from MRI scan.")
    parser.add_argument("--image", type=str, required=True, help="Path to MRI image file.")
    parser.add_argument("--model", type=str, default=str(config.MODEL_PATH), help="Path to .keras model file.")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"Error: Image file does not exist: {image_path}")
        sys.exit(1)

    classifier = BrainTumorClassifier(model_path=args.model)
    result = classifier.predict(image_path)

    print("\n" + "=" * 50)
    print("        BRAIN TUMOR PREDICTION RESULT")
    print("=" * 50)
    print(f" Image:       {image_path.name}")
    print(f" Diagnosis:   {result['label']}")
    print(f" Confidence:  {result['confidence']:.2f}%")
    print("-" * 50)
    print(" Class Probabilities:")
    for cls_name, prob in result["probabilities"].items():
        print(f"   - {config.CLASS_LABELS.get(cls_name, cls_name):<25}: {prob * 100:.2f}%")
    print("=" * 50)


if __name__ == "__main__":
    main()
