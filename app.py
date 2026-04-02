import streamlit as st
import joblib
import numpy as np

# Load the saved model
model = joblib.load('heart_disease_model.pkl')

# App title
st.title("❤️ Heart Disease Prediction App")
st.write("Enter the patient details below to predict heart disease risk.")

# Input fields
age = st.slider("Age", 20, 80, 50)

sex = st.selectbox("Sex", ["Male", "Female"])
sex = 1 if sex == "Male" else 0

cp = st.selectbox("Chest Pain Type", [
    "Typical Angina",
    "Atypical Angina", 
    "Non-Anginal",
    "Asymptomatic"
])
cp_map = {"Typical Angina": 3, "Atypical Angina": 2, 
          "Non-Anginal": 1, "Asymptomatic": 0}
cp = cp_map[cp]

trestbps = st.slider("Resting Blood Pressure", 80, 200, 120)
chol = st.slider("Cholesterol Level", 100, 570, 250)

fbs = st.selectbox("Fasting Blood Sugar > 120", ["No", "Yes"])
fbs = 1 if fbs == "Yes" else 0

restecg = st.selectbox("Resting ECG Result", [
    "Normal", 
    "ST-T Wave Abnormality",
    "Left Ventricular Hypertrophy"
])
restecg_map = {"Normal": 0, 
               "ST-T Wave Abnormality": 1, 
               "Left Ventricular Hypertrophy": 2}
restecg = restecg_map[restecg]

thalch = st.slider("Maximum Heart Rate", 60, 220, 150)

exang = st.selectbox("Exercise Induced Chest Pain", ["No", "Yes"])
exang = 1 if exang == "Yes" else 0

oldpeak = st.slider("ST Depression (Oldpeak)", 0.0, 6.0, 1.0)

# Predict button
if st.button("🔍 Predict Now"):
    input_data = np.array([[age, sex, cp, trestbps, chol, 
                            fbs, restecg, thalch, exang, oldpeak]])
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]
    
    st.markdown("---")
    if prediction == 1:
        st.error(f"⚠️ HIGH RISK of Heart Disease")
        st.write(f"Risk probability: {probability[1]*100:.1f}%")
    else:
        st.success(f"✅ LOW RISK of Heart Disease")
        st.write(f"Low risk probability: {probability[0]*100:.1f}%")

st.markdown("---")
st.write("⚕️ This app is for educational purposes only.")

