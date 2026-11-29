"""
Streamlit Web Application: Brain Tumor Detection Using Xception Deep Learning.
Designed for 100% offline operation in medical and clinical environments.
"""

import os
import json
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd
import streamlit as st

import config
from utils.preprocessing import preprocess_image_for_model
from utils.visualization import create_prediction_bar_chart
from predict import BrainTumorClassifier

# Page Configuration
st.set_page_config(
    page_title="NeuroScan AI — Brain Tumor Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Dark blue, light blue, clean clinical white palette)
st.markdown("""
<style>
    /* Global Styles */
    .main {
        background-color: #f8fafc;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Header Styles */
    .title-banner {
        background: linear-gradient(135deg, #0f2b48 0%, #1a4975 100%);
        padding: 24px 32px;
        border-radius: 12px;
        color: #ffffff;
        margin-bottom: 24px;
        box-shadow: 0 4px 12px rgba(15, 43, 72, 0.15);
    }
    .title-banner h1 {
        margin: 0;
        font-size: 28px;
        font-weight: 700;
        letter-spacing: -0.5px;
        color: #ffffff !important;
    }
    .title-banner p {
        margin: 8px 0 0 0;
        font-size: 15px;
        color: #b0cbe8;
    }
    
    /* Cards */
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
        margin-bottom: 16px;
    }
    .metric-card-title {
        font-size: 13px;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-card-value {
        font-size: 28px;
        font-weight: 700;
        color: #0f2b48;
        margin-top: 4px;
    }
    
    /* Diagnosis Badge */
    .diagnosis-badge-glioma {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 700;
        display: inline-block;
    }
    .diagnosis-badge-meningioma {
        background-color: #fef3c7;
        color: #92400e;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 700;
        display: inline-block;
    }
    .diagnosis-badge-pituitary {
        background-color: #e0e7ff;
        color: #3730a3;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 700;
        display: inline-block;
    }
    .diagnosis-badge-notumor {
        background-color: #dcfce7;
        color: #166534;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 700;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_cached_classifier():
    """Loads and caches the model for rapid offline inference."""
    try:
        return BrainTumorClassifier(model_path=config.MODEL_PATH)
    except FileNotFoundError:
        return None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


# Sidebar Navigation
with st.sidebar:
    st.markdown("### 🧠 NeuroScan AI")
    st.caption("AI-Powered Brain MRI Diagnostics")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["Home Page", "MRI Prediction", "Model Performance", "About Project"],
        index=1
    )

    st.markdown("---")
    st.markdown("#### System Information")
    st.info(
        "**Mode:** 100% Offline\n\n"
        "**Architecture:** Xception CNN\n\n"
        "**Input Dimensions:** 299×299 RGB\n\n"
        "**Categories:** 4 Types"
    )
    st.caption("Final Year Capstone Project\nTeam: Arshmeet Singh & Marneni Venkat Nithin")


# Page A: Home Page
if page == "Home Page":
    st.markdown("""
    <div class="title-banner">
        <h1>🧠 Brain Tumor Detection Using Artificial Intelligence</h1>
        <p>A Deep Learning Clinical Decision Support Platform based on the Xception Architecture</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("### Project Overview")
        st.write(
            """
            This academic research project implements an automated, high-precision deep learning diagnostic 
            system designed to detect and categorize brain tumors from Magnetic Resonance Imaging (MRI) scans.
            
            By employing the **Xception (Extreme Inception)** convolutional neural network with depthwise separable 
            convolutions and transfer learning, the system extracts subtle morphological and spatial patterns from brain 
            scans to classify them into four clinically relevant categories.
            """
        )

        st.markdown("### Key Objectives")
        st.markdown("""
        - **Accurate Multi-Class Classification:** Differentiate between **Glioma**, **Meningioma**, **Pituitary**, and **No Tumor (Healthy)**.
        - **Depthwise Separable Convolutions:** Utilize Xception's split spatial and channel convolutions for maximum parameter efficiency.
        - **Explainable AI (Grad-CAM):** Provide interpretable visual heatmaps highlighting exact anatomical tumor regions.
        - **100% Offline Capability:** Guaranteed complete local execution for sensitive healthcare workflows with no internet dependency.
        """)

    with col2:
        st.markdown("### Technical Stack")
        st.markdown("""
        - **Python 3.12**
        - **TensorFlow / Keras 2.x**
        - **Xception Architecture**
        - **OpenCV & CLAHE Enhancement**
        - **Streamlit Framework**
        - **Scikit-Learn & Matplotlib**
        - **NumPy & Pandas**
        """)

        st.markdown("### Project Team")
        st.info(
            "**Arshmeet Singh** — `99230041236`\n\n"
            "**Marneni Venkat Nithin** — `99230041229`"
        )


# Page B: MRI Prediction
elif page == "MRI Prediction":
    st.markdown("""
    <div class="title-banner">
        <h1>🔬 MRI Scan Diagnostic Prediction</h1>
        <p>Upload a brain MRI scan or choose a sample image for real-time classification and visual localization.</p>
    </div>
    """, unsafe_allow_html=True)

    classifier = load_cached_classifier()

    if classifier is None:
        st.warning(
            f"⚠️ **Model Not Found**: Could not find `{config.MODEL_PATH.name}` in the `model/` directory.\n\n"
            "To train the model on your dataset, execute: `python train.py` from your terminal.\n\n"
            "If you have an existing trained `.keras` weights file, place it into the `model/` folder."
        )

    # Image Input Section
    input_source = st.radio("Select Image Source:", ["Upload MRI File", "Select from Pre-loaded Samples"], horizontal=True)

    selected_image = None
    image_title = ""

    if input_source == "Upload MRI File":
        uploaded_file = st.file_uploader(
            "Upload Brain MRI Scan (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            help="Select an axial, coronal, or sagittal T1/T2 MRI brain scan."
        )
        if uploaded_file is not None:
            try:
                selected_image = Image.open(uploaded_file).convert("RGB")
                image_title = uploaded_file.name
            except Exception as e:
                st.error(f"Error opening image: {e}")

    else:
        # Load samples from sample_images directory
        sample_files = []
        if config.SAMPLE_IMAGES_DIR.exists():
            for cls_folder in config.SAMPLE_IMAGES_DIR.iterdir():
                if cls_folder.is_dir():
                    for f in cls_folder.glob("*.*"):
                        if f.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                            sample_files.append((f"{cls_folder.name}: {f.name}", f))

        if sample_files:
            sample_choice = st.selectbox(
                "Choose a sample MRI scan:",
                options=[s[0] for s in sample_files]
            )
            for name, path in sample_files:
                if name == sample_choice:
                    selected_image = Image.open(path).convert("RGB")
                    image_title = path.name
                    break
        else:
            st.info("No sample images found in `sample_images/`. Please upload an image above.")

    # Run Prediction if image is loaded
    if selected_image is not None:
        col_img, col_pred = st.columns([1, 1.2])

        with col_img:
            st.markdown("#### Uploaded MRI Scan")
            st.image(selected_image, caption=image_title, use_container_width=True)

        with col_pred:
            st.markdown("#### Diagnostic Analysis")
            if classifier is not None:
                with st.spinner("Analyzing scan with Xception network..."):
                    result = classifier.predict(selected_image, generate_cam=True)

                predicted_class = result["predicted_class"]
                confidence = result["confidence"]
                badge_class = f"diagnosis-badge-{predicted_class}"

                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-card-title">Primary Diagnosis</div>
                        <div class="metric-card-value" style="font-size: 24px; color: #0f2b48;">
                            {result['label']}
                        </div>
                        <div style="margin-top: 10px;">
                            <span class="{badge_class}">Confidence: {confidence:.2f}%</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                # Confidence breakdown chart
                st.markdown("##### Prediction Probability Distribution")
                chart = create_prediction_bar_chart(result["probabilities"])
                st.pyplot(chart)

            else:
                st.info("Please train or provide the model to run prediction.")

        # Grad-CAM Explainable AI Panel
        if classifier is not None and result.get("gradcam_overlay") is not None:
            st.markdown("---")
            st.markdown("### 🔍 Explainable AI (Grad-CAM) Visual Localization")
            st.caption(
                "Grad-CAM visualizes the feature maps of the final depthwise separable convolution layer. "
                "Warm regions (red/yellow) indicate critical areas that drove the classification decision."
            )

            gcol1, gcol2 = st.columns(2)
            with gcol1:
                st.image(selected_image, caption="Original MRI Scan", use_container_width=True)
            with gcol2:
                st.image(result["gradcam_overlay"], caption="Grad-CAM Tumor Attention Heatmap", use_container_width=True)


# Page C: Model Performance
elif page == "Model Performance":
    st.markdown("""
    <div class="title-banner">
        <h1>📊 Model Evaluation & Validation Metrics</h1>
        <p>Quantitative analysis and training dynamics of the Xception model on independent test sets.</p>
    </div>
    """, unsafe_allow_html=True)

    # Metric Cards Row
    m1, m2, m3, m4 = st.columns(4)

    metrics_data = None
    if config.METRICS_JSON_PATH.exists():
        with open(config.METRICS_JSON_PATH, "r") as f:
            metrics_data = json.load(f)

    if metrics_data:
        with m1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-title">Test Accuracy</div>
                <div class="metric-card-value">{metrics_data.get('test_accuracy', 0) * 100:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-title">Test Loss</div>
                <div class="metric-card-value">{metrics_data.get('test_loss', 0):.4f}</div>
            </div>
            """, unsafe_allow_html=True)
        with m3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-title">Macro Precision</div>
                <div class="metric-card-value">{metrics_data.get('precision_macro', 0) * 100:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)
        with m4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-title">Macro F1-Score</div>
                <div class="metric-card-value">{metrics_data.get('f1_macro', 0) * 100:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("Run `python train.py` or `python evaluate.py` to generate complete evaluation statistics.")

    st.markdown("### Training Dynamics")
    pcol1, pcol2 = st.columns(2)

    with pcol1:
        if config.ACCURACY_PLOT_PATH.exists():
            st.image(str(config.ACCURACY_PLOT_PATH), caption="Training vs Validation Accuracy", use_container_width=True)
        else:
            st.warning("Accuracy curve not found. Run training to generate.")

    with pcol2:
        if config.LOSS_PLOT_PATH.exists():
            st.image(str(config.LOSS_PLOT_PATH), caption="Training vs Validation Loss", use_container_width=True)
        else:
            st.warning("Loss curve not found. Run training to generate.")

    st.markdown("---")
    st.markdown("### Confusion Matrix & Classification Breakdown")
    ccol1, ccol2 = st.columns([1.2, 1])

    with ccol1:
        if config.CONFUSION_MATRIX_PATH.exists():
            st.image(str(config.CONFUSION_MATRIX_PATH), caption="Confusion Matrix on Test Dataset", use_container_width=True)
        else:
            st.warning("Confusion matrix plot not found.")

    with ccol2:
        if metrics_data and "class_report" in metrics_data:
            st.markdown("#### Per-Class Metrics")
            rows = []
            for cls in config.CLASSES:
                if cls in metrics_data["class_report"]:
                    c_info = metrics_data["class_report"][cls]
                    rows.append({
                        "Class": config.CLASS_LABELS.get(cls, cls),
                        "Precision": f"{c_info['precision']*100:.2f}%",
                        "Recall": f"{c_info['recall']*100:.2f}%",
                        "F1-Score": f"{c_info['f1-score']*100:.2f}%",
                        "Support": int(c_info['support'])
                    })
            if rows:
                df = pd.DataFrame(rows)
                st.dataframe(df, use_container_width=True, hide_index=True)


# Page D: About Project
elif page == "About Project":
    st.markdown("""
    <div class="title-banner">
        <h1>📖 Project Methodology & Architecture</h1>
        <p>Detailed architectural, clinical, and implementation documentation.</p>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["Methodology & Flow", "Xception Architecture", "Dataset Details", "Ethics & Limitations"])

    with tab1:
        st.markdown("### End-to-End System Pipeline")
        st.write(
            """
            The system executes a multi-stage machine learning workflow:
            1. **Data Acquisition:** High-resolution brain MRI scans collected across 4 categories.
            2. **Preprocessing & Normalization:** Resizing to 299×299, CLAHE contrast enhancement, and [-1, 1] normalization.
            3. **Data Augmentation:** Flips, rotations, and zooms applied during training to prevent overfitting.
            4. **Feature Extraction:** Depthwise separable convolutions extract hierarchical spatial features.
            5. **Classification:** Global Average Pooling and Dense Softmax head generates class probabilities.
            6. **Grad-CAM Visualization:** Backward gradient propagation illuminates relevant tumor regions.
            """
        )

    with tab2:
        st.markdown("### Why Xception?")
        st.write(
            """
            **Xception** (Extreme Inception) replaces standard convolutions with **Depthwise Separable Convolutions**:
            - **Depthwise Convolution:** Performs a spatial convolution independently on each channel of the input image.
            - **Pointwise Convolution (1×1):** Computes a linear combination across channels.
            
            This decoupled approach significantly reduces the total number of parameters and computational cost 
            while achieving higher accuracy compared to traditional CNN architectures like VGG-16 or ResNet-50.
            """
        )

    with tab3:
        st.markdown("### Dataset Distribution")
        st.write(
            """
            - **Source:** Kaggle Brain Tumor MRI Dataset (~7,100 total labeled images)
            - **Classes (4):**
              1. **Glioma:** Malignant tumors originating in glial cells.
              2. **Meningioma:** Typically slow-growing tumors arising from the meninges.
              3. **Pituitary:** Tumors affecting the pituitary gland at the skull base.
              4. **No Tumor:** Normal, healthy brain MRI scans.
            - **Dataset Partitioning:**
              - **Training:** 70%
              - **Validation:** 10%
              - **Testing:** 20%
            """
        )

    with tab4:
        st.markdown("### Sustainability, Ethics & Clinical Limitations")
        st.warning(
            "⚠️ **Clinical Disclaimer:** This tool is designed strictly as a clinical decision-support "
            "aid for academic research. It is **not** a standalone diagnostic device. All predictions must "
            "be reviewed and verified by a licensed radiologist or medical professional."
        )
        st.markdown("""
        - **Data Privacy:** All inference runs 100% locally. No patient data or scan images are transmitted over the internet.
        - **Bias Mitigation:** Evaluated with class-balanced metrics (precision, recall, macro F1-score) to prevent majority-class bias.
        """)
