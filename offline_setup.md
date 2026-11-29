# Offline Setup & Execution Guide: Brain Tumor Detection AI

This guide provides step-by-step instructions for running the **Brain Tumor Detection System** in a **100% air-gapped / offline environment** without an internet connection.

---

## 1. Overview of Offline Capabilities

The system is strictly designed with no external cloud dependencies:
- **Zero Cloud APIs**: No external inference servers, no AWS/GCP/Azure endpoints.
- **Local Model Storage**: All model weights are stored directly in `model/brain_tumor_model.keras`.
- **Local Assets & Styles**: Streamlit dashboard uses native system fonts and local CSS styles.
- **Local Evaluation**: Plots, metrics, and Grad-CAM calculations are computed entirely on your laptop.

---

## 2. One-Time Setup (While Connected to Internet)

If you are preparing a USB drive or laptop for an offline demo or exam viva:

### Step 2.1: Clone/Copy the Project
Place the `brain_tumor_detection` folder onto the machine.

### Step 2.2: Download Python Wheels (Optional Wheelhouse)
To allow installing Python packages without internet, run this command once while online:
```bash
pip download -r requirements.txt -d wheelhouse
```
This downloads all `.whl` files into the `wheelhouse/` folder.

### Step 2.3: Pre-download Xception ImageNet Weights
When first training the model, TensorFlow checks `~/.keras/models/xception_weights_tf_dim_ordering_tf_kernels_notop.h5`.
Once downloaded or trained once, the weights are permanently cached locally in:
- Windows: `C:\Users\<YOUR_USER>\.keras\models\`
- Linux/Mac: `~/.keras/models/`

Alternatively, once you run `python train.py` and produce `model/brain_tumor_model.keras`, the model file is completely self-contained and never contacts the internet again!

---

## 3. Installing Dependencies 100% Offline

When on an offline laptop:

### If Using Pre-Downloaded Wheels:
```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Windows Command Prompt:
.venv\Scripts\activate.bat

# Install packages with zero internet
pip install --no-index --find-links=wheelhouse -r requirements.txt
```

---

## 4. Running the Application Offline

Once the virtual environment is activated:

### Run the Medical Dashboard:
```bash
streamlit run app.py
```
Open your browser to: `http://localhost:8501`

### Run Command-Line Prediction:
```bash
python predict.py --image sample_images/glioma/sample_glioma_1.jpg
```

### Run Model Evaluation:
```bash
python evaluate.py
```

---

## 5. Verification Checklist for Offline Presentation

- [x] Model file exists at `model/brain_tumor_model.keras`.
- [x] Sample images are present in `sample_images/` for instant demo.
- [x] Disconnect Wi-Fi / turn on Airplane Mode.
- [x] Execute `streamlit run app.py` and verify all 4 tabs load smoothly.
- [x] Test uploading an MRI scan and verify diagnosis + Grad-CAM heatmap appear.
