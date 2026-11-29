"""
Grad-CAM (Gradient-weighted Class Activation Mapping) for Xception Model.
Provides visual explanations of the model predictions by highlighting regions
in the MRI scan that contributed most strongly to the classification decision.
"""

import numpy as np
import cv2
import tensorflow as tf
from typing import Tuple, Optional


def find_target_layer_name(model: tf.keras.Model) -> Optional[str]:
    """
    Finds the last convolutional or separable convolutional layer name in the model.
    For Xception, this is typically 'block14_sepconv2_act' or 'block14_sepconv2'.
    """
    # Check within base model if nested
    for layer in reversed(model.layers):
        if hasattr(layer, "layers"):  # Sub-model or base model
            for sub_layer in reversed(layer.layers):
                if isinstance(sub_layer, (tf.keras.layers.Conv2D, tf.keras.layers.SeparableConv2D)):
                    return sub_layer.name
                if "sepconv" in sub_layer.name or "conv" in sub_layer.name:
                    return sub_layer.name
        elif isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.SeparableConv2D)):
            return layer.name
        elif "sepconv" in layer.name or "conv" in layer.name:
            return layer.name
            
    # Default fallback for Xception
    return "block14_sepconv2_act"


def generate_gradcam_heatmap(
    model: tf.keras.Model,
    preprocessed_img: np.ndarray,
    target_class_idx: Optional[int] = None,
    target_layer_name: Optional[str] = None
) -> np.ndarray:
    """
    Generates a Grad-CAM heatmap for a given input image and class.
    
    Args:
        model: Trained Keras Xception model.
        preprocessed_img: Preprocessed input tensor of shape (1, H, W, 3).
        target_class_idx: Index of class to explain. If None, uses top predicted class.
        target_layer_name: Name of target convolutional layer.
        
    Returns:
        2D heatmap array normalized to [0, 1].
    """
    if target_layer_name is None:
        target_layer_name = find_target_layer_name(model)

    try:
        # Build gradient model mapping input -> (last conv activations, predictions)
        grad_model = tf.keras.models.Model(
            inputs=[model.inputs],
            outputs=[model.get_layer(target_layer_name).output, model.output]
        )
    except Exception:
        # Handle case where Xception is wrapped in a Sequential or custom layer
        for layer in model.layers:
            if hasattr(layer, "get_layer"):
                try:
                    inner_output = layer.get_layer(target_layer_name).output
                    grad_model = tf.keras.models.Model(
                        inputs=[layer.input],
                        outputs=[inner_output, model.output]
                    )
                    break
                except Exception:
                    pass
        else:
            # If layer extraction fails, return empty heatmap
            h, w = preprocessed_img.shape[1:3]
            return np.zeros((h, w), dtype=np.float32)

    # Convert numpy array to tf.Tensor for gradient tracking
    if not isinstance(preprocessed_img, tf.Tensor):
        img_tensor = tf.convert_to_tensor(preprocessed_img, dtype=tf.float32)
    else:
        img_tensor = preprocessed_img

    with tf.GradientTape() as tape:
        tape.watch(img_tensor)
        conv_outputs, predictions = grad_model(img_tensor)
        if target_class_idx is None:
            target_class_idx = tf.argmax(predictions[0])
        class_channel = predictions[:, target_class_idx]

    # Gradients of predicted class with respect to output feature map
    grads = tape.gradient(class_channel, conv_outputs)
    
    # Global average pooling of gradients (importance weights)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Multiply each channel by its weight
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Apply ReLU to focus on features that positively contributed to class
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + tf.keras.backend.epsilon())
    return heatmap.numpy()


def overlay_gradcam(
    original_rgb_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET
) -> np.ndarray:
    """
    Overlays Grad-CAM heatmap onto the original RGB MRI image.
    
    Args:
        original_rgb_image: uint8 RGB image of shape (H, W, 3).
        heatmap: 2D float array in [0, 1].
        alpha: Heatmap blending factor (0 to 1).
        colormap: OpenCV colormap (default cv2.COLORMAP_JET).
        
    Returns:
        uint8 RGB image with overlaid heatmap.
    """
    h, w = original_rgb_image.shape[:2]
    resized_heatmap = cv2.resize(heatmap, (w, h))

    # Convert normalized heatmap to uint8
    heatmap_uint8 = np.uint8(255 * resized_heatmap)

    # Apply colormap
    color_heatmap = cv2.applyColorMap(heatmap_uint8, colormap)
    color_heatmap = cv2.cvtColor(color_heatmap, cv2.COLOR_BGR2RGB)

    # Superimpose heatmap with original image
    superimposed = np.float32(color_heatmap) * alpha + np.float32(original_rgb_image) * (1.0 - alpha)
    superimposed = np.clip(superimposed, 0, 255).astype(np.uint8)
    return superimposed
