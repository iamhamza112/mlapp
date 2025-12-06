import streamlit as st
import numpy as np
import mlflow.sklearn

# Load model
model = mlflow.sklearn.load_model("model")

FEATURE_NAMES = [
    'status_encoded',
    'stage_encoded',
    'environment_encoded',
    'hour',
    'month',
    'success_rate',
    'task_count',
    'task_type_encoded',
    'branch_type_encoded',
    'job_type_encoded',
    'day_of_week_encoded'
]

st.set_page_config(page_title="ML Prediction App", layout="centered")
st.title("ML Prediction App")
st.write("Enter numeric values below:")

col1, col2 = st.columns(2)

inputs = []

# Render input fields
for i, name in enumerate(FEATURE_NAMES):
    col = col1 if i < 6 else col2
    with col:
        val = st.text_input(label=name, value="", key=f"input_{name}")
        # Convert to float for prediction
        try:
            val_float = float(val) if val.strip() != "" else 0
        except:
            val_float = 0
        inputs.append(val_float)

# Predict button
if st.button("Predict"):
    input_array = np.array([inputs])
    prediction = model.predict(input_array)[0]
    st.success(f"Prediction: {prediction}")
