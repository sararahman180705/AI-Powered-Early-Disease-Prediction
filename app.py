
import streamlit as st
import pandas as pd
import joblib
import os

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------
st.set_page_config(
    page_title="AI-Powered Early Disease Prediction",
    page_icon="🩺",
    layout="wide"
)

# -----------------------------
# LOAD TRAINED MODELS
# -----------------------------
@st.cache_resource
def load_models():
    models = {
        "Diabetes": joblib.load("diabetes_model.pkl"),
        "Heart Disease": joblib.load("heart_disease_model.pkl"),
        "Kidney Disease": joblib.load("kidney_disease_model.pkl"),
        "Liver Disease": joblib.load("liver_disease_model.pkl")
    }
    return models

try:
    models = load_models()
except Exception as e:
    st.error(f"Could not load models: {e}")
    st.stop()

# -----------------------------
# WEBSITE HEADER
# -----------------------------
st.title("🩺 AI-Powered Early Disease Prediction")

st.write(
    "An AI-powered academic screening prototype "
    "that estimates disease risk using machine learning."
)

st.warning(
    "This tool is for educational and research purposes only. "
    "It is not a medical diagnosis or a substitute for professional advice."
)

st.divider()

# -----------------------------
# DISEASE SELECTION
# -----------------------------
disease = st.selectbox(
    "Select a disease to assess:",
    [
        "Diabetes",
        "Heart Disease",
        "Kidney Disease",
        "Liver Disease"
    ]
)

st.subheader(f"{disease} Risk Assessment")

# -----------------------------
# PREDICTION FUNCTION
# -----------------------------
def make_prediction(model, input_data):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error("The model indicates a higher likelihood of the disease.")
    else:
        st.success("The model indicates a lower likelihood of the disease.")

    st.metric("Estimated model probability", f"{probability * 100:.2f}%")

    st.caption(
        "This probability is a model output, not a clinically validated "
        "estimate of an individual's actual risk."
    )

# -----------------------------
# DIABETES FORM
# -----------------------------
if disease == "Diabetes":

    st.write("Enter the following health measurements:")

    with st.form("diabetes_form"):

        pregnancies = st.number_input("Pregnancies", 0, 20, 1)
        glucose = st.number_input("Glucose", 0.0, 300.0, 120.0)
        blood_pressure = st.number_input("Blood Pressure", 0.0, 200.0, 70.0)
        skin_thickness = st.number_input("Skin Thickness", 0.0, 100.0, 20.0)
        insulin = st.number_input("Insulin", 0.0, 900.0, 80.0)
        bmi = st.number_input("BMI", 0.0, 100.0, 25.0)
        dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
        age = st.number_input("Age", 1, 120, 30)

        submitted = st.form_submit_button("Predict Diabetes Risk")

    if submitted:
        input_data = pd.DataFrame([{
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": blood_pressure,
            "SkinThickness": skin_thickness,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": dpf,
            "Age": age
        }])

        for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
            input_data[col] = input_data[col].replace(0, float("nan"))

        make_prediction(models["Diabetes"], input_data)

# -----------------------------
# HEART DISEASE FORM
# -----------------------------
elif disease == "Heart Disease":

    st.write("Enter the required heart health measurements:")

    with st.form("heart_form"):

        age = st.number_input("Age", 1, 120, 45)
        sex = st.selectbox("Sex", [("Male", 1), ("Female", 0)])
        cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3])
        trestbps = st.number_input("Resting Blood Pressure", 80, 250, 120)
        chol = st.number_input("Cholesterol", 100, 600, 200)
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
        restecg = st.selectbox("Resting ECG", [0, 1, 2])
        thalach = st.number_input("Maximum Heart Rate", 60, 250, 150)
        exang = st.selectbox("Exercise Induced Angina", [0, 1])
        oldpeak = st.number_input("ST Depression", 0.0, 10.0, 1.0)
        slope = st.selectbox("Slope", [0, 1, 2])
        ca = st.selectbox("Number of Major Vessels", [0, 1, 2, 3, 4])
        thal = st.selectbox("Thal", [3, 6, 7])

        submitted = st.form_submit_button("Predict Heart Disease Risk")

    if submitted:
        input_data = pd.DataFrame([{
            "age": age,
            "sex": sex[1],
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal
        }])

        make_prediction(models["Heart Disease"], input_data)

# -----------------------------
# KIDNEY DISEASE FORM
# -----------------------------
elif disease == "Kidney Disease":

    st.write("Enter the kidney health measurements:")

    with st.form("kidney_form"):

        age = st.number_input("Age", 1, 120, 45)
        bp = st.number_input("Blood Pressure", 50, 200, 80)
        sg = st.number_input("Specific Gravity", 1.000, 1.030, 1.020, format="%.3f")
        al = st.selectbox("Albumin Level", [0, 1, 2, 3, 4, 5])
        su = st.selectbox("Sugar Level", [0, 1, 2, 3, 4, 5])
        rbc = st.selectbox("Red Blood Cells", ["normal", "abnormal"])
        pc = st.selectbox("Pus Cell", ["normal", "abnormal"])
        pcc = st.selectbox("Pus Cell Clumps", ["notpresent", "present"])
        ba = st.selectbox("Bacteria", ["notpresent", "present"])
        bgr = st.number_input("Blood Glucose Random", 50, 500, 120)
        bu = st.number_input("Blood Urea", 1.0, 400.0, 40.0)
        sc = st.number_input("Serum Creatinine", 0.1, 30.0, 1.2)
        sod = st.number_input("Sodium", 80.0, 200.0, 135.0)
        pot = st.number_input("Potassium", 1.0, 15.0, 4.5)
        hemo = st.number_input("Haemoglobin", 1.0, 25.0, 13.0)
        pcv = st.number_input("Packed Cell Volume", 5, 60, 40)
        wbcc = st.number_input("White Blood Cell Count", 1000, 30000, 8000)
        rbcc = st.number_input("Red Blood Cell Count", 1.0, 10.0, 5.0)
        htn = st.selectbox("Hypertension", ["yes", "no"])
        dm = st.selectbox("Diabetes Mellitus", ["yes", "no"])
        cad = st.selectbox("Coronary Artery Disease", ["yes", "no"])
        appet = st.selectbox("Appetite", ["good", "poor"])
        pe = st.selectbox("Pedal Edema", ["yes", "no"])
        ane = st.selectbox("Anaemia", ["yes", "no"])

        submitted = st.form_submit_button("Predict Kidney Disease Risk")

    if submitted:
        input_data = pd.DataFrame([{
            "age": age, "bp": bp, "sg": sg, "al": al, "su": su,
            "rbc": rbc, "pc": pc, "pcc": pcc, "ba": ba,
            "bgr": bgr, "bu": bu, "sc": sc, "sod": sod, "pot": pot,
            "hemo": hemo, "pcv": pcv, "wbcc": wbcc, "rbcc": rbcc,
            "htn": htn, "dm": dm, "cad": cad, "appet": appet,
            "pe": pe, "ane": ane
        }])

        make_prediction(models["Kidney Disease"], input_data)

# -----------------------------
# LIVER DISEASE FORM
# -----------------------------
elif disease == "Liver Disease":

    st.write("Enter the liver health measurements:")

    with st.form("liver_form"):

        age = st.number_input("Age", 1, 120, 40)
        gender = st.selectbox("Gender", ["Male", "Female"])
        total_bilirubin = st.number_input("Total Bilirubin", 0.0, 100.0, 1.0)
        direct_bilirubin = st.number_input("Direct Bilirubin", 0.0, 50.0, 0.3)
        alkaline_phosphotase = st.number_input("Alkaline Phosphotase", 0, 2000, 200)
        alamine_aminotransferase = st.number_input("Alamine Aminotransferase", 0, 2000, 30)
        aspartate_aminotransferase = st.number_input("Aspartate Aminotransferase", 0, 2000, 30)
        total_proteins = st.number_input("Total Proteins", 0.0, 15.0, 6.5)
        albumin = st.number_input("Albumin", 0.0, 10.0, 3.5)
        ag_ratio = st.number_input("Albumin and Globulin Ratio", 0.0, 5.0, 1.0)

        submitted = st.form_submit_button("Predict Liver Disease Risk")

    if submitted:
        input_data = pd.DataFrame([{
            "Age": age,
            "Gender": gender,
            "Total_Bilirubin": total_bilirubin,
            "Direct_Bilirubin": direct_bilirubin,
            "Alkaline_Phosphotase": alkaline_phosphotase,
            "Alamine_Aminotransferase": alamine_aminotransferase,
            "Aspartate_Aminotransferase": aspartate_aminotransferase,
            "Total_Proteins": total_proteins,
            "Albumin": albumin,
            "Albumin_and_Globulin_Ratio": ag_ratio
        }])

        make_prediction(models["Liver Disease"], input_data)

# -----------------------------
# FOOTER
# -----------------------------
st.divider()

st.caption(
    "AI-Powered Early Disease Prediction | Academic Final-Year Project"
)
