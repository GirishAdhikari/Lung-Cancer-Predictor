import streamlit as st
import numpy as np
import joblib
from pathlib import Path
from src.models.logistic_regression import LogisticRegression

# -----------------------------
# Page configuration
# -----------------------------

st.set_page_config(
    page_title="Lung Cancer Prediction",
    page_icon="🫁",
    layout="centered"
)

# -----------------------------
# Load model
# -----------------------------

PROJECT_ROOT = Path(__file__).parent
MODEL_PATH = PROJECT_ROOT / "models" / "logistic_regression.pkl"

model = joblib.load(MODEL_PATH)

# -----------------------------
# Page heading
# -----------------------------

st.title("Lung Cancer Prediction")
st.caption("A machine learning classification project")

st.warning(
    "Educational demonstration only. This model is not "
    "medically validated and must not be used for diagnosis "
    "or medical decisions."
)

st.divider()

# -----------------------------
# Input section
# -----------------------------

st.subheader("Patient Information")

age = st.number_input(
    "Age",
    min_value=1,
    max_value=120,
    value=45
)

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

st.subheader("Lifestyle & Symptoms")

questions = [
    "Smoking",
    "Yellow fingers",
    "Anxiety",
    "Peer pressure",
    "Chronic disease",
    "Fatigue",
    "Allergy",
    "Wheezing",
    "Alcohol consuming",
    "Coughing",
    "Shortness of breath",
    "Swallowing difficulty",
    "Chest pain"
]

answers = {}

for question in questions:
    answers[question] = st.selectbox(
        question,
        ["No", "Yes"],
        key=question
    )

# -----------------------------
# Prediction
# -----------------------------

st.divider()

if st.button("Predict", type="primary", use_container_width=True):

    # Convert inputs to numerical values
    gender_value = 1 if gender == "Male" else 0

    binary_values = [
        1 if answers[q] == "Yes" else 0
        for q in questions
    ]

    # Construct feature array
    X = np.array([[
        gender_value,
        age,
        *binary_values
    ]], dtype=float)
    print(X)

    # Model prediction
    prediction, probability = model.predict(X)

    prediction = int(np.asarray(prediction).reshape(-1)[0])
    probability = float(np.asarray(probability).reshape(-1)[0])

    # Display result
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Model prediction: Positive")
    else:
        st.success("Model prediction: Negative")

    st.metric(
        "Model probability for positive class",
        f"{probability * 100:.2f}%"
    )

    st.caption(
        "This probability is a model output, not a clinically "
        "validated estimate of an individual's cancer risk."
    )
