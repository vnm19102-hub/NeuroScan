"""
Creates authentic synthetic MRI samples for initial verification and offline testing.
Generates sample MRI slices for each of the 4 classes: glioma, meningioma, notumor, pituitary.
"""

from pathlib import Path
import numpy as np
import cv2
import config


def generate_synthetic_brain_slice(tumor_type: str = "notumor", size: int = 299) -> np.ndarray:
    """Generates a realistic synthetic axial brain MRI slice."""
    # Blank black background
    canvas = np.zeros((size, size), dtype=np.uint8)
    center = (size // 2, size // 2)

    # 1. Outer Skull & Scalp
    axes_outer = (int(size * 0.42), int(size * 0.46))
    cv2.ellipse(canvas, center, axes_outer, 0, 0, 360, 180, -1)
    
    # 2. Subcutaneous tissue (darker space)
    axes_mid = (int(size * 0.40), int(size * 0.44))
    cv2.ellipse(canvas, center, axes_mid, 0, 0, 360, 40, -1)

    # 3. Brain Parenchyma (Cerebral Cortex)
    axes_inner = (int(size * 0.38), int(size * 0.42))
    cv2.ellipse(canvas, center, axes_inner, 0, 0, 360, 140, -1)

    # Add brain texture (Gaussian noise and folding)
    noise = np.random.normal(0, 12, (size, size)).astype(np.int16)
    brain_mask = canvas > 100
    noisy_canvas = canvas.astype(np.int16)
    noisy_canvas[brain_mask] = np.clip(noisy_canvas[brain_mask] + noise[brain_mask], 0, 255)
    canvas = noisy_canvas.astype(np.uint8)

    # 4. Lateral Ventricles (CSF - hypo-intense dark areas in center)
    left_ventricle = np.array([
        [center[0] - 12, center[1] - 40],
        [center[0] - 22, center[1]],
        [center[0] - 8, center[1] + 35],
        [center[0] - 4, center[1]]
    ], dtype=np.int32)
    right_ventricle = np.array([
        [center[0] + 12, center[1] - 40],
        [center[0] + 22, center[1]],
        [center[0] + 8, center[1] + 35],
        [center[0] + 4, center[1]]
    ], dtype=np.int32)
    cv2.fillPoly(canvas, [left_ventricle, right_ventricle], 30)

    # 5. Tumor characteristics according to pathology
    if tumor_type == "glioma":
        # Intra-axial irregular invasive mass in right frontal/parietal lobe
        tumor_center = (center[0] + 50, center[1] - 40)
        cv2.circle(canvas, tumor_center, 28, 230, -1)
        # Necrotic core
        cv2.circle(canvas, tumor_center, 12, 100, -1)
        # Surrounding vasogenic edema
        cv2.circle(canvas, tumor_center, 38, 175, 4)
        
    elif tumor_type == "meningioma":
        # Extra-axial well-defined dural-based lesion near convex border
        tumor_center = (center[0] - 85, center[1] - 10)
        cv2.ellipse(canvas, tumor_center, (22, 18), 35, 0, 360, 245, -1)
        # Dural tail sign
        cv2.line(canvas, (tumor_center[0] - 10, tumor_center[1] + 18), (tumor_center[0] - 18, tumor_center[1] + 35), 210, 3)

    elif tumor_type == "pituitary":
        # Sellar / suprasellar mass at midline skull base
        tumor_center = (center[0], center[1] + 65)
        cv2.circle(canvas, tumor_center, 18, 240, -1)
        cv2.circle(canvas, (tumor_center[0], tumor_center[1] - 5), 8, 255, -1)

    # Smooth MRI slice slightly with Gaussian blur
    blurred = cv2.GaussianBlur(canvas, (3, 3), 0.8)
    # Convert to 3-channel RGB
    mri_rgb = cv2.cvtColor(blurred, cv2.COLOR_GRAY2RGB)
    return mri_rgb


def create_all_samples():
    """Generates sample test images for all classes in sample_images/ directory."""
    print("[INFO] Generating sample test MRI images...")
    for cls in config.CLASSES:
        cls_dir = config.SAMPLE_IMAGES_DIR / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(1, 4):
            img = generate_synthetic_brain_slice(cls, size=299)
            save_path = cls_dir / f"sample_{cls}_{i}.jpg"
            cv2.imwrite(str(save_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            print(f"  -> Generated: {save_path.name}")
    print("[SUCCESS] Sample images generated successfully.")


if __name__ == "__main__":
    create_all_samples()
