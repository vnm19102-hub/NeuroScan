"""
Preprocessing and Dataset Utilities for Brain Tumor Detection using Xception.

Provides:
- MRI image loading, resizing, and normalization.
- Feature enhancement (CLAHE for medical contrast enhancement).
- Dataset validation and train/val/test splitting (70% / 10% / 20%).
- Data augmentation generators.
"""

import os
import shutil
from pathlib import Path
from typing import Tuple, Dict, List, Optional
import numpy as np
import cv2
from PIL import Image

import config


def enhance_mri_contrast(image_rgb: np.ndarray) -> np.ndarray:
    """
    Applies CLAHE (Contrast Limited Adaptive Histogram Equalization)
    to enhance MRI contrast while preserving delicate tissue boundaries.
    """
    # Convert RGB to LAB color space
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    
    # Apply CLAHE to the L-channel
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l_channel)
    
    # Merge and convert back to RGB
    enhanced_lab = cv2.merge((cl, a_channel, b_channel))
    enhanced_rgb = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
    return enhanced_rgb


def preprocess_image_for_model(
    image_input,
    target_size: Tuple[int, int] = config.IMAGE_SIZE,
    apply_clahe: bool = True
) -> np.ndarray:
    """
    Preprocesses an MRI image for Xception inference or training.
    
    Args:
        image_input: File path (str/Path), PIL Image, or NumPy array.
        target_size: (height, width) tuple, defaults to (299, 299).
        apply_clahe: Whether to apply contrast enhancement.
        
    Returns:
        np.ndarray with shape (1, target_size[0], target_size[1], 3)
        normalized to [-1, 1] range as required by Xception.
    """
    if isinstance(image_input, (str, Path)):
        if not os.path.exists(image_input):
            raise FileNotFoundError(f"Image not found at: {image_input}")
        img = cv2.imread(str(image_input))
        if img is None:
            raise ValueError(f"Unable to read image at: {image_input}")
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif isinstance(image_input, Image.Image):
        img_rgb = np.array(image_input.convert("RGB"))
    elif isinstance(image_input, np.ndarray):
        if len(image_input.shape) == 2:
            img_rgb = cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
        elif image_input.shape[2] == 4:
            img_rgb = cv2.cvtColor(image_input, cv2.COLOR_RGBA2RGB)
        else:
            img_rgb = image_input.copy()
    else:
        raise TypeError("Unsupported image input type. Use file path, PIL Image, or NumPy array.")

    # Apply CLAHE contrast enhancement for medical imaging
    if apply_clahe:
        img_rgb = enhance_mri_contrast(img_rgb)

    # Resize to model dimensions
    resized = cv2.resize(img_rgb, (target_size[1], target_size[0]), interpolation=cv2.INTER_CUBIC)

    # Normalize to [-1, 1] for Xception (equivalent to tf.keras.applications.xception.preprocess_input)
    normalized = (resized.astype(np.float32) / 127.5) - 1.0

    # Expand batch dimension
    batch_image = np.expand_dims(normalized, axis=0)
    return batch_image


def inspect_dataset_distribution(base_dir: Path) -> Dict[str, Dict[str, int]]:
    """
    Scans dataset directories (train, validation, test) and counts images per class.
    
    Returns:
        Dictionary mapping split -> {class_name: count}
    """
    report = {}
    splits = ["train", "validation", "test"]
    
    for split in splits:
        split_path = base_dir / split
        report[split] = {}
        if not split_path.exists():
            continue
            
        for class_name in config.CLASSES:
            class_folder = split_path / class_name
            if class_folder.exists():
                images = [
                    f for f in class_folder.iterdir()
                    if f.suffix.lower() in [".jpg", ".jpeg", ".png"]
                ]
                report[split][class_name] = len(images)
            else:
                report[split][class_name] = 0
                
    return report


def split_raw_dataset(
    source_dir: Path,
    target_dataset_dir: Path = config.DATASET_DIR,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    test_ratio: float = 0.20,
    seed: int = 42
) -> Dict[str, int]:
    """
    Splits an unorganized raw dataset into train (70%), validation (10%), and test (20%).
    Ensures zero data leakage between splits.
    
    Args:
        source_dir: Directory containing subfolders for each class
        target_dataset_dir: Destination directory
        train_ratio: Proportion for training (default 0.70)
        val_ratio: Proportion for validation (default 0.10)
        test_ratio: Proportion for testing (default 0.20)
        seed: Random seed for reproducibility
    """
    import random
    random.seed(seed)
    
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5, "Ratios must sum to 1.0"
    
    counts = {"train": 0, "validation": 0, "test": 0}
    
    for class_name in config.CLASSES:
        # Check source class directory (allow lowercase and capitalized)
        src_class_path = source_dir / class_name
        if not src_class_path.exists():
            for alt_name in [class_name.capitalize(), class_name.title(), class_name.replace("notumor", "no_tumor")]:
                alt_path = source_dir / alt_name
                if alt_path.exists():
                    src_class_path = alt_path
                    break
                    
        if not src_class_path.exists():
            print(f"Warning: Class folder '{class_name}' not found in {source_dir}")
            continue

        images = [
            f for f in src_class_path.iterdir()
            if f.is_file() and f.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ]
        random.shuffle(images)
        total_imgs = len(images)
        
        n_train = int(total_imgs * train_ratio)
        n_val = int(total_imgs * val_ratio)
        
        splits = {
            "train": images[:n_train],
            "validation": images[n_train:n_train + n_val],
            "test": images[n_train + n_val:]
        }
        
        for split_name, split_files in splits.items():
            dest_dir = target_dataset_dir / split_name / class_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            for file_path in split_files:
                shutil.copy2(file_path, dest_dir / file_path.name)
            counts[split_name] += len(split_files)
            
    return counts
