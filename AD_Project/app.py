
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Alzheimer Detection System",
    page_icon="🧠",
    layout="wide"
)

# =====================================================
# LOAD MODELS
# =====================================================

@st.cache_resource
def load_models():

    stage1_model = joblib.load(
        BASE_DIR / "final_xgboost_model.pkl"
    )

    stage1_scaler = joblib.load(
        BASE_DIR / "final_scaler.pkl"
    )

    stage2_model = joblib.load(
        BASE_DIR / "stage2_xgboost_model.pkl"
    )

    stage2_scaler = joblib.load(
        BASE_DIR / "stage2_scaler.pkl"
    )

    return (
        stage1_model,
        stage1_scaler,
        stage2_model,
        stage2_scaler
    )


(
    stage1_model,
    stage1_scaler,
    stage2_model,
    stage2_scaler
) = load_models()

# =====================================================
# HOSPITAL DATABASE
# =====================================================

hospital_db = {

    "Delhi": [
        "Apollo Hospital",
        "Max Super Speciality Hospital",
        "BLK-Max Hospital",
        "AIIMS New Delhi"
    ],

    "Mumbai": [
        "Kokilaben Dhirubhai Ambani Hospital",
        "Lilavati Hospital",
        "Nanavati Max Hospital",
        "Jaslok Hospital"
    ],

    "Bangalore": [
        "NIMHANS",
        "Manipal Hospital",
        "Apollo Hospital",
        "Fortis Hospital"
    ],

    "Jaipur": [
        "EHCC Hospital",
        "Fortis Escorts Hospital",
        "Manipal Hospital",
        "SDMH Hospital"
    ],

    "Hyderabad": [
        "Yashoda Hospital",
        "Apollo Hospital",
        "KIMS Hospital",
        "CARE Hospitals"
    ],

    "Chennai": [
        "Apollo Hospitals",
        "Fortis Malar",
        "MIOT International",
        "MGM Healthcare"
    ],

    "Kolkata": [
        "Apollo Gleneagles",
        "Fortis Hospital",
        "Medica Superspecialty",
        "AMRI Hospital"
    ],

    "Ahmedabad": [
        "Zydus Hospital",
        "Sterling Hospital",
        "Zydus Hospital",
        "Shalby Hospital"
    ]
}

# =====================================================
# FILE LOADER
# =====================================================

def load_file(file):

    name = file.name.lower()

    if name.endswith(".csv"):
        return pd.read_csv(file)

    elif name.endswith(".tsv"):
        return pd.read_csv(file, sep="\t")

    elif name.endswith(".xlsx"):
        return pd.read_excel(file)

    elif name.endswith(".xls"):
        return pd.read_excel(file)

    return None


# =====================================================
# TITLE
# =====================================================

st.title(
    "🧠 Alzheimer's Disease Detection System"
)

st.caption(
    "Early Detection of Alzheimer's Disease Using EEG Signals"
)

st.warning(
    "For research and educational purposes only. "
    "This application is not a clinical diagnostic tool. "
    "Use anonymized or sample EEG data only."
)

# =====================================================
# SAMPLE EEG DATASETS
# =====================================================

st.subheader("📥 Download Sample EEG Datasets")

st.caption(
    "Don't have an EEG feature file? Download a sample "
    "CSV file and upload it below to explore the prediction system."
)

sample_dir = BASE_DIR / "sample_data"

samples = {
    "Healthy": "healthy_sample.csv",
    "Mild": "mild_sample.csv",
    "Moderate": "moderate_sample.csv",
    "Severe": "severe_sample.csv"
}

cols = st.columns(4)

for col, (label, filename) in zip(cols, samples.items()):

    sample_path = sample_dir / filename

    with col:

        if sample_path.is_file():

            if sample_path.stat().st_size <= 10 * 1024 * 1024:

                st.download_button(
                    label=f"⬇ Download {label}",
                    data=sample_path.read_bytes(),
                    file_name=filename,
                    mime="text/csv",
                    key=f"sample_{label}",
                    use_container_width=True
                )

            else:

                st.warning(
                    f"{label} sample is too large."
                )

        else:

            st.info(
                f"{label} sample unavailable."
            )

st.caption(
    "Samples are provided for demonstration only. "
    "Dataset categories and model predictions may differ."
)

st.divider()

# =====================================================
# FILE UPLOAD
# =====================================================

st.markdown(
    "### Upload EEG Feature File"
)

uploaded_file = st.file_uploader(
    "Choose File",
    type=["csv", "tsv", "xlsx", "xls"]
)

# =====================================================
# MAIN
# =====================================================

if uploaded_file is not None:

    try:

        df = load_file(uploaded_file)

        if df is None or df.empty:

            st.error(
                "The uploaded file is empty or unsupported."
            )

            st.stop()

        if df.shape[1] < 18:

            st.error(
                "The file must contain at least 18 EEG features."
            )

            st.stop()

        st.success(
            f"📂 File Uploaded Successfully: {uploaded_file.name}"
        )

        # =============================================
        # FEATURES
        # =============================================

        X = df.iloc[:, :18].apply(
            pd.to_numeric,
            errors="raise"
        ).values

        if not np.isfinite(X).all():

            st.error(
                "The EEG features contain missing or invalid values."
            )

            st.stop()

        # =============================================
        # STAGE 1
        # =============================================

        X1 = stage1_scaler.transform(X)

        preds1 = stage1_model.predict(X1)

        vote1 = Counter(
            preds1
        ).most_common(1)[0][0]

        st.markdown("---")

        st.subheader("Stage-1 Detection")

        # =============================================
        # HEALTHY CLASS
        # =============================================

        if vote1 == 0:

            st.success(
                "🟢 Predicted Class: Healthy"
            )

            st.metric(
                "Model Prediction",
                "Healthy"
            )

            st.info(
                "The model classified the uploaded EEG features "
                "as belonging to the healthy class. "
                "This does not rule out Alzheimer's disease."
            )

        # =============================================
        # ALZHEIMER CLASS
        # =============================================

        else:

            st.error(
                "🔴 Predicted Class: Alzheimer's Disease"
            )

            # =========================================
            # STAGE 2
            # =========================================

            X2 = stage2_scaler.transform(X)

            preds2 = stage2_model.predict(X2)

            probs2 = stage2_model.predict_proba(X2)

            vote2 = Counter(
                preds2
            ).most_common(1)[0][0]

            mean_prob = np.mean(
                probs2,
                axis=0
            )

            class_names = {
                0: "Mild",
                1: "Moderate",
                2: "Severe"
            }

            disease = class_names[int(vote2)]

            model_classes = list(
                stage2_model.classes_
            )

            class_index = model_classes.index(vote2)

            confidence = mean_prob[class_index] * 100

            st.subheader("Stage-2 Classification")

            # =========================================
            # CLASSIFICATION RESULTS
            # =========================================

            if disease == "Mild":

                st.success(
                    "🟡 Prediction: Mild Alzheimer's Disease"
                )

            elif disease == "Moderate":

                st.warning(
                    "🟠 Prediction: Moderate Alzheimer's Disease"
                )

            else:

                st.error(
                    "🔴 Prediction: Severe Alzheimer's Disease"
                )

            st.metric(
                "Mean Model Probability for Predicted Class",
                f"{confidence:.2f}%"
            )

            st.caption(
                "Model probability is not clinical certainty "
                "or validated diagnostic accuracy."
            )

            # =========================================
            # STAGE-BASED RISK LABEL
            # =========================================

            if disease == "Mild":

                risk_level = "LOW"

                st.warning(
                    "🟡 LOW - Stage-based model label"
                )

            elif disease == "Moderate":

                risk_level = "MEDIUM"

                st.warning(
                    "🟠 MEDIUM - Stage-based model label"
                )

            else:

                risk_level = "HIGH"

                st.error(
                    "🔴 HIGH - Stage-based model label"
                )

            st.caption(
                "This label is based on the predicted stage "
                "and is not a validated clinical risk assessment."
            )

            # =========================================
            # BAR CHART
            # =========================================

            chart_df = pd.DataFrame({

                "Class": [
                    class_names[int(c)]
                    for c in model_classes
                ],

                "Probability": mean_prob

            })

            st.subheader(
                "Probability Distribution"
            )

            st.bar_chart(
                chart_df.set_index("Class")
            )

            # =========================================
            # PIE CHART
            # =========================================

            fig = px.pie(
                chart_df,
                names="Class",
                values="Probability",
                title="Prediction Probability",
                color_discrete_sequence=[
                    "#2ECC71",
                    "#F39C12",
                    "#E74C3C"
                ]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # =========================================
            # HOSPITAL INFORMATION
            # =========================================

            st.markdown("---")

            st.subheader(
                "🏥 Hospital Information"
            )

            st.caption(
                "Illustrative hospital directory. "
                "Verify specialist availability directly "
                "with the hospital."
            )

            for city, hospitals in hospital_db.items():

                st.markdown(f"### 📍 {city}")

                for hospital in dict.fromkeys(hospitals):

                    st.write(f"🏥 {hospital}")

            # =========================================
            # DOWNLOAD REPORT
            # =========================================

            report = f"""
ALZHEIMER'S DISEASE DETECTION REPORT

Early Detection of Alzheimer's Disease Using EEG Signals

--------------------------------------------------

Uploaded File: {uploaded_file.name}

Model Prediction: {disease}

Mean Model Probability: {confidence:.2f}%

Stage-Based Model Label: {risk_level}

--------------------------------------------------

This report is generated by a machine learning model
for research and educational purposes only.

Model probability is not clinical certainty.
The stage-based label is not a validated risk assessment.

Consult a qualified neurologist for clinical diagnosis.
"""

            st.download_button(
                label="📄 Download Report",
                data=report,
                file_name="alzheimer_report.txt",
                mime="text/plain"
            )

        st.markdown("---")

        st.caption(
            "For Research & Educational Purposes Only. "
            "Consult a Neurologist for Clinical Diagnosis."
        )

    except Exception as e:

        st.error(
            f"Error processing the uploaded file: {str(e)}"
        )
