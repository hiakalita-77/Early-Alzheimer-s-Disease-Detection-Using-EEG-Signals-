import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
import plotly.express as px

from collections import Counter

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
    BASE_DIR / BASE_DIR / "final_xgboost_model.pkl"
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
# CITY DATABASE
# =====================================================
doctor_db = {

    "delhi": [
        "Apollo Hospital",
        "Max Super Speciality Hospital",
        "BLK-Max Hospital",
        "AIIMS New Delhi"
    ],

    "mumbai": [
        "Kokilaben Dhirubhai Ambani Hospital",
        "Lilavati Hospital",
        "Nanavati Max Hospital",
        "Jaslok Hospital"
    ],

    "bangalore": [
        "NIMHANS",
        "Manipal Hospital",
        "Apollo Hospital",
        "Fortis Hospital"
    ],

    "jaipur": [
        "EHCC Hospital",
        "Fortis Escorts Hospital",
        "Manipal Hospital",
        "SDMH Hospital"
    ],

    "hyderabad": [
        "Yashoda Hospital",
        "Apollo Hospital",
        "KIMS Hospital",
        "CARE Hospitals"
    ],

    "chennai": [
        "Apollo Hospitals",
        "Fortis Malar",
        "MIOT International",
        "MGM Healthcare"
    ],

    "kolkata": [
        "Apollo Gleneagles",
        "Fortis Hospital",
        "Medica Superspecialty",
        "AMRI Hospital"
    ],

    "ahmedabad": [
        "Apollo Hospital",
        "Zydus Hospital",
        "Sterling Hospital",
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
        return pd.read_csv(
            file,
            sep="\t"
        )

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

        df = load_file(
            uploaded_file
        )

        st.success(
            f"📂 File Uploaded Successfully : {uploaded_file.name}"
        )

        # ==========================================
        # FEATURES
        # ==========================================
        X = df.iloc[:, :18].values

        # ==========================================
        # STAGE 1
        # ==========================================
        X1 = stage1_scaler.transform(
            X
        )

        preds1 = stage1_model.predict(
            X1
        )

        vote1 = Counter(
            preds1
        ).most_common(1)[0][0]

        st.markdown("---")

        st.subheader(
            "Stage-1 Detection"
        )

        # ==========================================
        # HEALTHY
        # ==========================================
        if vote1 == 0:

            st.success(
                "🟢 HEALTHY SUBJECT"
            )

            st.metric(
                "Diagnosis",
                "Healthy"
            )

            st.success(
                "No Alzheimer's Disease Indicators Found"
            )

            st.balloons()
        # ==========================================
        # DISEASED
        # ==========================================
        else:

            st.error(
                "🔴 Alzheimer's Disease Detected"
            )

            # ======================================
            # STAGE 2
            # ======================================
            X2 = stage2_scaler.transform(
                X
            )

            preds2 = stage2_model.predict(
                X2
            )

            probs2 = stage2_model.predict_proba(
                X2
            )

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

            disease = class_names[
                int(vote2)
            ]

            confidence = np.max(
                mean_prob
            ) * 100

            st.subheader(
                "Stage-2 Classification"
            )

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
                "Confidence",
                f"{confidence:.2f}%"
            )

            # =====================================
            # RISK LEVEL BASED ON DISEASE STAGE
            # =====================================

            if disease == "Mild":

                st.warning(
                    "🟡 LOW RISK"
                )

            elif disease == "Moderate":

                st.warning(
                    "🟠 MEDIUM RISK"
                )

            elif disease == "Severe":

                st.error(
                    "🔴 HIGH RISK"
                )

            # ======================================
            # BAR CHART
            # ======================================
            chart_df = pd.DataFrame({

                "Class": [
                    "Mild",
                    "Moderate",
                    "Severe"
                ],

                "Probability": [
                    mean_prob[0],
                    mean_prob[1],
                    mean_prob[2]
                ]
            })

            st.subheader(
                "Probability Distribution"
            )

            st.bar_chart(
                chart_df.set_index(
                    "Class"
                )
            )

            # ======================================
            # PIE CHART
            # ======================================
            fig = px.pie(
                chart_df,
                names="Class",
                values="Probability",
                title="Prediction Probability"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # ======================================
            # CITY
            # ======================================
            st.markdown("---")

            st.subheader(
                "🏥 Recommended Alzheimer's Care Hospitals"
            )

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
                    "Apollo Hospital",
                    "Zydus Hospital",
                    "Sterling Hospital",
                    "Shalby Hospital"
                ]
            }

            for city, hospitals in hospital_db.items():

                st.markdown(f"### 📍 {city}")

                for hospital in hospitals:
                    st.write(f"🏥 {hospital}")

            # ======================================
            # REPORT
            # ======================================
            report = f"""
Alzheimer Detection Report

Prediction : {disease}

Confidence : {confidence:.2f} %

Risk Level : {"HIGH" if confidence >=90 else "MEDIUM" if confidence >=70 else "LOW"}
"""

            st.download_button(

                "📄 Download Report",

                report,

                file_name="alzheimer_report.txt"
            )

        st.markdown("---")

        st.caption(
            "For Research & Educational Purposes Only. Consult a Neurologist for Clinical Diagnosis."
        )

    except Exception as e:

        st.error(
            str(e)
        )