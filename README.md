
# Early Detection of Alzheimer's Disease Using EEG Signals

## Overview

This project focuses on the early detection and classification of Alzheimer's disease using Electroencephalography (EEG) signals and machine learning.

A two-stage XGBoost classification approach is used to distinguish between healthy and Alzheimer's disease classes and further classify the predicted disease into Mild, Moderate and Severe stages.

An interactive web application is developed using Streamlit, allowing users to upload EEG feature files, view predictions, visualize probability distributions and download reports.

## Live Demo

[Click here to access the application](https://alzheimers-eeg-detection.streamlit.app/)

## Objectives

- Explore EEG features for Alzheimer's disease detection.
- Classify healthy and Alzheimer's disease samples.
- Classify predicted disease into different stages.
- Visualize model prediction probabilities.
- Develop a user-friendly web application.

## Technologies Used

- Python
- Machine Learning
- XGBoost
- Scikit-learn
- Streamlit
- Pandas
- NumPy
- Plotly
- Joblib

## Project Methodology

1. EEG feature collection
2. Data preprocessing
3. Feature scaling
4. Model training using XGBoost
5. Stage-1 classification
6. Stage-2 classification
7. Prediction visualization
8. Web application deployment


## Sample EEG Datasets

Download the following sample EEG feature files to explore
the Alzheimer's Disease Detection System.

| Dataset Category | Download |
|---|---|
| Healthy | [Download CSV](AD_Project/sample_data/healthy_sample.csv) |
| Mild | [Download CSV](AD_Project/sample_data/mild_sample.csv) |
| Moderate | [Download CSV](AD_Project/sample_data/moderate_sample.csv) |
| Severe | [Download CSV](AD_Project/sample_data/severe_sample.csv) |

### How to Test the Application

1. Open the [Live Application](https://alzheimers-eeg-detection.streamlit.app/).
2. Download any sample EEG dataset.
3. Upload the downloaded CSV file.
4. View the model prediction and probability distribution, where available.
5. Download the prediction report, where available.

**Disclaimer:** This project is intended for research and
educational purposes only, not clinical diagnosis.
Dataset categories and model predictions may differ.


## Classification Approach

### Stage 1: Disease Detection

The first model classifies the uploaded EEG features into:

- Healthy
- Alzheimer's Disease

### Stage 2: Disease Classification

If the first model predicts Alzheimer's disease, the second model further classifies the sample into:

- Mild
- Moderate
- Severe

## Application Features

- Interactive Streamlit dashboard
- EEG feature file upload
- CSV, TSV, XLSX and XLS file support
- Two-stage XGBoost classification
- Prediction probability visualization
- Bar charts and pie charts
- Hospital information directory
- Downloadable prediction reports

## Application Preview

### Dashboard

![Dashboard](screenshots/dashboard.png)

### Data Visualization

![Data Visualization](screenshots/visualization.png)

### Prediction Results

![Prediction Results](screenshots/prediction.png)

## Project Structure

```
AD-GitHub/
│
├── AD_Project/
│   ├── app.py
│   ├── requirements.txt
│   ├── finaltrain1.py
│   ├── finaltrain2.py
│   ├── train1.py
│   ├── train2.py
│   ├── split1.py
│   ├── split2.py
│   ├── final_scaler.pkl
│   ├── final_xgboost_model.pkl
│   ├── stage2_scaler.pkl
│   └── stage2_xgboost_model.pkl
│
├── screenshots/
│   ├── dashboard.png
│   ├── visualization.png
│   └── prediction.png
│
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/hiakalita-77/Early-Alzheimer-s-Disease-Detection-Using-EEG-Signals-.git
```

### 2. Navigate to the project directory

```bash
cd Early-Alzheimer-s-Disease-Detection-Using-EEG-Signals-
cd AD_Project
```

### 3. Install the required dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser at:

http://localhost:8501

## How to Use

1. Open the application.
2. Upload an EEG feature file.
3. View the Stage-1 classification result.
4. View the Stage-2 classification result, if applicable.
5. Explore the prediction probability charts.
6. Download the generated prediction report, if available.

The first 18 columns of the uploaded file must contain numerical EEG features in the same order used during model training.

## Dataset

The original EEG dataset is not included in this repository. The trained models and scalers are provided for running the application.

## Deployment

The application is deployed using Streamlit Community Cloud.

Live Application:
https://alzheimers-eeg-detection.streamlit.app/

## Future Improvements

- Improve model performance using additional EEG datasets.
- Explore deep learning approaches for EEG classification.
- Improve feature extraction techniques.
- Enhance the user interface.
- Evaluate model performance using independent datasets.

## Academic Project

Developed as a B.Tech major project.

**Department:** Information Technology

**University:** North-Eastern Hill University (NEHU), Shillong

## Disclaimer

This project is developed for academic, research and educational purposes only. It is not a clinically validated diagnostic system.

Model predictions and probabilities should not be considered medical diagnoses. Consult a qualified medical professional for clinical evaluation.

Use only anonymized or sample EEG data.

## Author

Hia Kalita

B.Tech in Information Technology

[GitHub Profile](https://github.com/hiakalita-77)
