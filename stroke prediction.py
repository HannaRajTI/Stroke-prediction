import streamlit as st
import pickle
import numpy as np


@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()

st.header("Patient Data & Prediction")

gender = st.radio("gender",["Male", "Female"])
age = st.slider("age", 0,82,40)
hypertension = st.slider("hypertension", 0,1)
heart_disease = st.slider("heart_disease", 0, 1)
ever_married = st.slider("ever_married", 0,1)
work_type = st.slider("work_type", 0, 4, 2)
Residence_type = st.slider("Residence_type", 0,1)
avg_glucose_level = st.slider("avg_glucose_level", 55.1, 191.8, 100.0)
bmi = st.slider("bmi", 10.3, 97.6, 50.0)
smoking_status = st.slider("smoking_status", 0, 3, 1)

gender_numeric = 1 if gender == "Male" else 0

input_data = np.array([
     gender_numeric,age, hypertension,	heart_disease,	ever_married,
    work_type,	Residence_type,	avg_glucose_level,	bmi,	smoking_status
]).reshape(1, -1)

st.write("### Collected Patient Data:")
st.json({
    "age": age,
    "gender": gender,
    "hypertension": hypertension,
    "heart_disease": heart_disease,
    "ever_married": ever_married,
    "work_type": work_type,
    "Residence_type": Residence_type,
    "avg_glucose_level": avg_glucose_level,
    "bmi": bmi,
    "smoking_status": smoking_status
})


if st.button("Predict"):
    prediction = model.predict(input_data)[0]  

    if prediction == 1:
        st.error("⚠️ High Risk: The model predicts a potential stroke.")
    else:
        st.success("✅ Low Risk: The model predicts low stroke risk.")