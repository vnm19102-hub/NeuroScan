# AI-Based Brain Tumor Classification Using Xception

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B.svg)](https://streamlit.io/)
[![Architecture](https://img.shields.io/badge/Architecture-Xception_CNN-green.svg)](https://arxiv.org/abs/1610.02357)
[![Execution](https://img.shields.io/badge/Execution-100%25_Offline-purple.svg)]()

> **Final-Year Academic Engineering Project**  
> **Team Members:**  
> - **Arshmeet Singh** — `99230041236`  
> - **Marneni Venkat Nithin** — `99230041229`

---

## 📌 1. Project Overview

Early and accurate diagnosis of brain tumors is vital for improving patient prognosis and clinical treatment planning. Conventional manual inspection of Magnetic Resonance Imaging (MRI) scans is subjective, labor-intensive, and susceptible to inter-observer variability.

This project introduces **NeuroScan AI**, a state-of-the-art diagnostic platform utilizing the **Xception (Extreme Inception)** deep convolutional neural network. The system classifies brain MRI scans into four distinct categories:
1. **Glioma Tumor**
2. **Meningioma Tumor**
3. **Pituitary Tumor**
4. **No Tumor (Healthy Brain)**

The platform provides an interactive, medical-grade **Streamlit Dashboard** running **100% locally and offline**, accompanied by **Grad-CAM (Gradient-weighted Class Activation Mapping)** to visualize tumor boundaries.

---

## 🧬 2. Architectural Highlights: Why Xception?

The **Xception** architecture replaces standard convolutional layers with **Depthwise Separable Convolutions**:
- **Depthwise Convolution:** Learns spatial representations independently across each channel.
- **Pointwise Convolution ($1 \times 1$):** Maps cross-channel correlations and linearly combines features.

### Key Benefits:
- **Parameter Efficiency:** Drastically fewer floating-point operations (FLOPs) compared to standard CNNs (e.g., VGG-16, ResNet-50).
- **Strong Generalization:** Mitigates overfitting on medical MRI scans when combined with transfer learning.
- **Explainability:** Seamless gradient propagation enables high-fidelity **Grad-CAM** localization.

```
Input MRI (299x299x3)
      │
      ▼
CLAHE Contrast Enhancement & Normalization [-1, 1]
      │
      ▼
Pretrained Xception Backbone (Depthwise Separable Convolutions)
      │
      ▼
Global Average Pooling 2D
      │
      ▼
Batch Normalization & Dense Layer (256 units, ReLU)
      │
      ▼
Dropout (0.4) for Regularization
      │
      ▼
Softmax Classification Layer (4 Classes)
      │
      ├──> Primary Diagnosis & Confidence Percentage
      └──> Grad-CAM Tumor Localization Heatmap
```

---

## 📊 3. Dataset Information

The model is trained on the benchmark **Brain Tumor MRI Dataset** from Kaggle (~7,023 labeled scans):
- **Partitioning Strategy (PPT-Compliant):**
  - **Training Set (70%):** ~4,916 images (augmented with rotation, zoom, flips).
  - **Validation Set (10%):** ~702 images (unaugmented, for checkpoint monitoring).
  - **Testing Set (20%):** ~1,405 images (held-out independent test set).

### Supported Categories:
| Class | Clinical Description |
| :--- | :--- |
| **Glioma** | Glial cell malignancy (astrocytomas, oligodendrogliomas) |
| **Meningioma** | Typically benign tumor arising from the protective brain meninges |
| **Pituitary** | Neoplasm originating in the sellar region of the pituitary gland |
| **No Tumor** | Normal, healthy cranial MRI scan with no pathologic lesions |

---

## 📁 4. Project Directory Structure

```text
brain_tumor_detection/
│
├── app.py                     # Streamlit Medical AI Dashboard
├── train.py                   # Complete Xception Training & Evaluation Pipeline
├── predict.py                 # Standalone CLI / Python Inference Engine
├── evaluate.py                # Standalone Test Set Evaluator
├── config.py                  # Global Project Configuration & Hyperparameters
├── create_sample_data.py      # Sample MRI Data Generator for Offline Testing
├── requirements.txt           # Pinned Python Dependencies
├── README.md                  # Comprehensive Documentation
├── offline_setup.md           # 100% Air-Gapped / Offline Execution Guide
├── .gitignore                 # Clean Git Configuration
│
├── model/
│   └── brain_tumor_model.keras   # Saved Trained Xception Model
│
├── dataset/
│   ├── train/                 # 70% Training Data
│   ├── validation/            # 10% Validation Data
│   └── test/                  # 20% Held-Out Test Data
│
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py       # CLAHE enhancement, normalization, generators
│   ├── gradcam.py             # Gradient-weighted Class Activation Mapping
│   └── visualization.py       # Matplotlib & Seaborn plotting utilities
│
├── outputs/
│   ├── accuracy.png           # Training vs. Validation Accuracy Plot
│   ├── loss.png               # Training vs. Validation Loss Plot
│   ├── confusion_matrix.png   # Evaluated Confusion Matrix Heatmap
│   └── metrics.json           # Serialized Test Metrics & Classification Report
│
└── sample_images/             # Pre-packaged sample MRI images for instant testing
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

---

## 🚀 5. Installation & Local Setup

### Prerequisites
- Python 3.10 to 3.12
- Windows 10/11, macOS, or Linux

### Step 1: Clone the Repository
```bash
git clone https://github.com/<your-username>/brain_tumor_detection.git
cd brain_tumor_detection
```

### Step 2: Create and Activate Virtual Environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Required Dependencies
```bash
pip install -r requirements.txt
```

---

## 💻 6. How to Run the Application

### Option A: Launch the Medical Dashboard (Recommended)
```bash
streamlit run app.py
```
Open your browser to `http://localhost:8501`.

### Option B: Run Command-Line Inference
```bash
python predict.py --image sample_images/glioma/sample_glioma_1.jpg
```

### Option C: Train the Model on New Data
```bash
python train.py
```

### Option D: Run Standalone Evaluation
```bash
python evaluate.py
```

---

## 🔌 7. 100% Offline Capability

The system operates entirely **offline** without active network connectivity:
- All model weights are stored locally in `model/brain_tumor_model.keras`.
- No external CDNs, fonts, or tracking scripts are loaded.
- For complete offline packaging instructions (including pre-downloaded wheelhouse), see [`offline_setup.md`](file:///offline_setup.md).

---

## 📜 8. Academic References

1. **Chollet, F. (2017).** *Xception: Deep Learning with Depthwise Separable Convolutions.* IEEE Conference on Computer Vision and Pattern Recognition (CVPR).
2. **Saleh, H. et al. (2020).** *Brain tumor classification using deep learning.* IEEE International Conference on Advent Trends in Multidisciplinary Research and Innovation.
3. **Sathya, R. et al. (2024).** *Employing Xception convolutional neural network through high-precision MRI analysis for brain tumor diagnosis.* Frontiers in Medicine.
4. **Selvaraju, R. R. et al. (2017).** *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.* IEEE International Conference on Computer Vision (ICCV).

---

## ⚖️ 9. Clinical Disclaimer & Ethics

This project is developed solely for **academic and research demonstration purposes**. It is not certified for clinical diagnostic use. AI predictions must always be validated by certified medical professionals and radiologists before clinical intervention.
