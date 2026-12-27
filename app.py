
import streamlit as st
import pandas as pd
import joblib
import os

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI-Powered Early Disease Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================================
# 2. SESSION STATE
# =====================================================

if "page" not in st.session_state:
    st.session_state.page = "Home"

if "selected_disease" not in st.session_state:
    st.session_state.selected_disease = "Diabetes"

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None


def navigate(page):
    st.session_state.page = page
    st.session_state.prediction_result = None


def select_disease(disease):
    st.session_state.selected_disease = disease
    st.session_state.page = "Assessment"
    st.session_state.prediction_result = None


# =====================================================
# 3. CUSTOM DESIGN
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #ffffff;
    color: #19324d;
}

.block-container {
    max-width: 1250px;
    padding-top: 1.2rem;
    padding-bottom: 3rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

/* NAVIGATION */

.nav-logo {
    font-size: 21px;
    font-weight: 800;
    color: #173653;
    line-height: 1.2;
}

.nav-subtitle {
    font-size: 12px;
    color: #718096;
}

div.stButton > button {
    border-radius: 9px;
    font-weight: 600;
    border: 1px solid #d5e2ed;
    transition: 0.2s;
}

div.stButton > button:hover {
    border-color: #2674b8;
    color: #2674b8;
}

/* HERO */

.hero {
    background: linear-gradient(115deg, #f5fbff 0%, #e5f2ff 100%);
    border-radius: 4px;
    padding: 75px 55px;
    min-height: 420px;
    border: 1px solid #edf4fa;
}

.hero-label {
    display: inline-block;
    background: #e3f1fc;
    color: #28699e;
    border: 1px solid #c9e1f4;
    border-radius: 25px;
    padding: 8px 17px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
    margin-bottom: 20px;
}

.hero h1 {
    color: #142f4d;
    font-size: 52px;
    line-height: 1.13;
    font-weight: 800;
    margin-bottom: 20px;
}

.hero h1 span {
    color: #2879bd;
}

.hero p {
    color: #61758a;
    font-size: 17px;
    line-height: 1.8;
    max-width: 620px;
}

/* SECTION HEADINGS */

.section-label {
    color: #3678a9;
    font-size: 11px;
    letter-spacing: 1.4px;
    font-weight: 700;
    text-align: center;
    margin-bottom: 10px;
}

.section-title {
    color: #183650;
    font-size: 29px;
    font-weight: 800;
    text-align: center;
    margin-bottom: 10px;
}

.section-description {
    color: #718096;
    text-align: center;
    font-size: 14px;
    margin-bottom: 30px;
}

/* DISEASE CARDS */

.disease-card {
    background: white;
    border: 1px solid #dce7ef;
    border-radius: 13px;
    overflow: hidden;
    min-height: 190px;
    box-shadow: 0 3px 12px rgba(25, 60, 90, 0.04);
}

.disease-card-top {
    height: 100px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 38px;
}

.diabetes-bg {
    background: #eaf5ff;
}

.heart-bg {
    background: #fff0ef;
}

.kidney-bg {
    background: #eaf8f6;
}

.liver-bg {
    background: #fff5e8;
}

.disease-card-content {
    padding: 14px;
}

.disease-card-content h4 {
    color: #1d3853;
    font-size: 14px;
    margin-bottom: 7px;
}

.disease-card-content p {
    color: #718096;
    font-size: 11px;
    line-height: 1.6;
}

/* GENERAL CARDS */

.info-card {
    background: white;
    border: 1px solid #dce6ee;
    border-radius: 12px;
    padding: 22px;
    min-height: 120px;
}

.info-card h4 {
    color: #1b3853;
    font-size: 15px;
}

.info-card p {
    color: #718096;
    font-size: 12px;
    line-height: 1.7;
}

/* ASSESSMENT */

.assessment-header {
    background: linear-gradient(120deg, #edf7ff, #f6fbff);
    padding: 30px;
    border-radius: 15px;
    border: 1px solid #dfebf5;
    margin-bottom: 25px;
}

.assessment-header h1 {
    color: #183650;
    font-size: 30px;
}

.assessment-header p {
    color: #718096;
}

/* FORMS */

[data-testid="stForm"] {
    background: white;
    border: 1px solid #e0e9f0;
    padding: 25px;
    border-radius: 14px;
}

[data-testid="stFormSubmitButton"] button {
    background: #286eae;
    color: white;
    border: none;
    min-height: 45px;
}

[data-testid="stFormSubmitButton"] button:hover {
    background: #185a94;
    color: white;
}

/* FOOTER */

.footer {
    background: #edf6ff;
    padding: 30px;
    border-radius: 12px;
    color: #60758a;
    font-size: 12px;
    line-height: 1.8;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. LOAD TRAINED MODELS
# =====================================================

@st.cache_resource
def load_models():

    return {
        "Diabetes": joblib.load("diabetes_model.pkl"),
        "Heart Disease": joblib.load("heart_disease_model.pkl"),
        "Kidney Disease": joblib.load("kidney_disease_model.pkl"),
        "Liver Disease": joblib.load("liver_disease_model.pkl")
    }


try:
    models = load_models()

except Exception as e:
    st.error("Unable to load the trained prediction models.")
    st.code(str(e))
    st.stop()


# =====================================================
# 5. DISEASE INFORMATION
# =====================================================

diseases = {
    "Diabetes": {
        "icon": "🩸",
        "style": "diabetes-bg",
        "description": "Assess diabetes risk using glucose, BMI and other metabolic indicators."
    },

    "Heart Disease": {
        "icon": "❤️",
        "style": "heart-bg",
        "description": "Explore cardiovascular risk using key indicators and cardiac measurements."
    },

    "Kidney Disease": {
        "icon": "🫘",
        "style": "kidney-bg",
        "description": "Review kidney health using urinalysis, blood tests and clinical measurements."
    },

    "Liver Disease": {
        "icon": "🩺",
        "style": "liver-bg",
        "description": "Evaluate liver health indicators using enzyme levels and laboratory results."
    }
}


# =====================================================
# 6. NAVIGATION BAR
# =====================================================

nav1, nav2, nav3, nav4, nav5, nav6 = st.columns(
    [2.8, 1, 1.5, 1, 0.8, 1.5]
)

with nav1:
    st.markdown("""
    <div class="nav-logo">✚ AI Disease Prediction</div>
    <div class="nav-subtitle">Clinical Intelligence Platform</div>
    """, unsafe_allow_html=True)

with nav2:
    if st.button("Home", use_container_width=True):
        navigate("Home")
        st.rerun()

with nav3:
    if st.button("Disease Prediction", use_container_width=True):
        navigate("Disease Prediction")
        st.rerun()

with nav4:
    if st.button("About", use_container_width=True):
        navigate("About")
        st.rerun()

with nav5:
    if st.button("Login", use_container_width=True):
        navigate("Login")
        st.rerun()

with nav6:
    if st.button("Create Account →", type="primary", use_container_width=True):
        navigate("Register")
        st.rerun()

st.divider()


# =====================================================
# 7. PREDICTION FUNCTION
# =====================================================

def make_prediction(disease, input_data):

    try:

        model = models[disease]
        input_df = pd.DataFrame([input_data])

        # Preserve the feature order used during training
        if hasattr(model, "feature_names_in_"):

            expected_features = list(model.feature_names_in_)

            missing = [
                feature for feature in expected_features
                if feature not in input_df.columns
            ]

            extra = [
                feature for feature in input_df.columns
                if feature not in expected_features
            ]

            if missing or extra:
                st.error(
                    "The assessment inputs do not match the "
                    "features expected by the trained model."
                )

                if missing:
                    st.write("Missing features:", missing)

                if extra:
                    st.write("Unexpected features:", extra)

                return

            input_df = input_df[expected_features]

        prediction = model.predict(input_df)[0]

        st.session_state.prediction_result = int(prediction)

        st.markdown("### Prediction Results")

        if prediction == 1:
            st.warning(
                f"The model predicts a potential positive result "
                f"for {disease}."
            )
        else:
            st.success(
                f"The model predicts a negative result for {disease}."
            )

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_df)[0]
            classes = list(model.classes_)

            if 1 in classes:

                probability = float(
                    probabilities[classes.index(1)]
                )

                st.metric(
                    "Model-estimated positive class probability",
                    f"{probability * 100:.1f}%"
                )

                st.progress(
                    min(max(probability, 0.0), 1.0)
                )

        st.info(
            "This tool is intended for educational and research "
            "purposes. Its predictions are not medical diagnoses "
            "and should not replace professional medical advice."
        )

    except Exception as e:

        st.error("The prediction could not be completed.")
        st.code(str(e))


# =====================================================
# 8. HOME PAGE
# =====================================================

if st.session_state.page == "Home":

    st.markdown("""
    <div class="hero">

        <div class="hero-label">
            ✧ &nbsp; AI-POWERED HEALTHCARE
        </div>

        <h1>
            AI-Powered Early<br>
            <span>Disease Prediction</span>
        </h1>

        <p>
            An intelligent healthcare platform that uses
            machine learning to analyse clinical information
            and support early disease risk assessment.
        </p>

    </div>
    """, unsafe_allow_html=True)

    st.write("")

    button1, button2, empty = st.columns([1.2, 1, 2])

    with button1:
        if st.button(
            "＋ Start Health Assessment →",
            type="primary",
            use_container_width=True
        ):
            navigate("Disease Prediction")
            st.rerun()

    with button2:
        if st.button(
            "Explore Disease Models",
            use_container_width=True
        ):
            navigate("Disease Prediction")
            st.rerun()

    st.write("")
    st.write("")

    st.markdown("""
    <div class="section-label">
        CLINICAL ASSESSMENT
    </div>

    <div class="section-title">
        Explore Disease Predictions
    </div>

    <div class="section-description">
        Choose from four specialised models built around
        clinical measurements for common conditions.
    </div>
    """, unsafe_allow_html=True)

    cols = st.columns(4)

    for i, (name, info) in enumerate(diseases.items()):

        with cols[i]:

            st.markdown(
                f"""
                <div class="disease-card">
                    <div class="disease-card-top {info['style']}">
                        {info['icon']}
                    </div>

                    <div class="disease-card-content">
                        <h4>{name} Prediction</h4>
                        <p>{info['description']}</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            if st.button(
                "View Assessment →",
                key=f"home_{name}",
                use_container_width=True
            ):
                select_disease(name)
                st.rerun()

    st.write("")
    st.write("")

    st.markdown("""
    <div style="
        background:#f1f8ff;
        padding:35px 25px;
        border-radius:8px;
    ">

        <div class="section-label">
            THE ASSESSMENT PROCESS
        </div>

        <div class="section-title">
            How the platform works
        </div>

        <div class="section-description">
            From entering clinical information to reviewing an assessment.
        </div>

    </div>
    """, unsafe_allow_html=True)

    steps = st.columns(4)

    step_data = [
        ("01", "Create an Account", "Set up an account to access your personal platform."),
        ("02", "Enter Medical Information", "Choose a model and enter the requested clinical measurements."),
        ("03", "AI Model Analysis", "The selected model processes the submitted information."),
        ("04", "View Prediction Results", "Review the model output and its limitations.")
    ]

    for col, item in zip(steps, step_data):

        with col:
            st.markdown(
                f"""
                <div class="info-card">
                    <div style="color:#347bb3;font-weight:700;">
                        {item[0]}
                    </div>
                    <h4>{item[1]}</h4>
                    <p>{item[2]}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.write("")
    st.write("")

    st.markdown("""
    <div class="section-label">
        PLATFORM FEATURES
    </div>

    <div class="section-title">
        Why choose this platform?
    </div>

    <div class="section-description">
        Explore the assessment process, from entering clinical
        data to interpreting a model's output.
    </div>
    """, unsafe_allow_html=True)

    features = [
        ("✧ AI-powered assessment", "Explore how machine learning can support early risk assessment."),
        ("⬡ Multiple disease assessments", "Separate clinical workflows for diabetes, heart, kidney and liver disease."),
        ("▥ Model evaluation", "Review model performance and evaluation metrics."),
        ("⚒ Explainable AI", "Understand how model explanations can help interpret predictions."),
        ("▣ Guided forms", "Work through clearly labelled clinical inputs."),
        ("◷ Assessment history", "A future feature for reviewing saved assessments.")
    ]

    for row in range(2):

        feature_cols = st.columns(3)

        for j in range(3):

            title, description = features[row * 3 + j]

            with feature_cols[j]:

                st.markdown(
                    f"""
                    <div class="info-card">
                        <h4>{title}</h4>
                        <p>{description}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    st.write("")
    st.write("")

    if st.button("Learn More About the Platform →"):
        navigate("About")
        st.rerun()


# =====================================================
# 9. DISEASE PREDICTION PAGE
# =====================================================

elif st.session_state.page == "Disease Prediction":

    st.markdown("""
    <div class="section-label">
        CLINICAL ASSESSMENT
    </div>

    <div class="section-title">
        Disease Prediction
    </div>

    <div class="section-description">
        Select a disease assessment to get started.
    </div>
    """, unsafe_allow_html=True)

    cols = st.columns(2)

    for i, (name, info) in enumerate(diseases.items()):

        with cols[i % 2]:

            st.markdown(
                f"""
                <div class="disease-card">
                    <div class="disease-card-top {info['style']}">
                        {info['icon']}
                    </div>

                    <div class="disease-card-content">
                        <h4>{name} Prediction</h4>
                        <p>{info['description']}</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            if st.button(
                f"Start {name} Assessment →",
                key=f"selection_{name}",
                use_container_width=True
            ):
                select_disease(name)
                st.rerun()


# =====================================================
# 10. INDIVIDUAL ASSESSMENT PAGES
# =====================================================

elif st.session_state.page == "Assessment":

    disease = st.session_state.selected_disease

    st.markdown(
        f"""
        <div class="assessment-header">
            <h1>{diseases[disease]['icon']} {disease} Assessment</h1>
            <p>
                Enter the requested clinical information
                to generate a model prediction.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    if st.button("← Back to Disease Selection"):
        navigate("Disease Prediction")
        st.rerun()

    # ---------------------------------------------
    # DIABETES
    # ---------------------------------------------

    if disease == "Diabetes":

        with st.form("diabetes_form"):

            st.subheader("Patient Clinical Information")

            col1, col2 = st.columns(2)

            with col1:

                pregnancies = st.number_input(
                    "Pregnancies", 0, 20, 1
                )

                glucose = st.number_input(
                    "Glucose", 0.0, 300.0, 120.0
                )

                blood_pressure = st.number_input(
                    "Blood Pressure", 0.0, 200.0, 70.0
                )

                skin_thickness = st.number_input(
                    "Skin Thickness", 0.0, 100.0, 20.0
                )

            with col2:

                insulin = st.number_input(
                    "Insulin", 0.0, 900.0, 80.0
                )

                bmi = st.number_input(
                    "BMI", 0.0, 80.0, 25.0
                )

                dpf = st.number_input(
                    "Diabetes Pedigree Function", 0.0, 3.0, 0.5
                )

                age = st.number_input(
                    "Age", 1, 120, 30
                )

            submit = st.form_submit_button(
                "Generate Prediction",
                use_container_width=True
            )

        if submit:

            input_data = {
                "Pregnancies": pregnancies,
                "Glucose": glucose,
                "BloodPressure": blood_pressure,
                "SkinThickness": skin_thickness,
                "Insulin": insulin,
                "BMI": bmi,
                "DiabetesPedigreeFunction": dpf,
                "Age": age
            }

            for key in [
                "Glucose", "BloodPressure",
                "SkinThickness", "Insulin", "BMI"
            ]:

                if input_data[key] == 0:
                    input_data[key] = float("nan")

            make_prediction("Diabetes", input_data)

    # ---------------------------------------------
    # HEART DISEASE
    # ---------------------------------------------

    elif disease == "Heart Disease":

        with st.form("heart_form"):

            st.subheader("Cardiovascular Information")

            col1, col2 = st.columns(2)

            with col1:

                age = st.number_input("Age", 1, 120, 50)

                sex = st.selectbox(
                    "Sex", ["Male", "Female"]
                )

                cp = st.selectbox(
                    "Chest Pain Type", [0, 1, 2, 3]
                )

                trestbps = st.number_input(
                    "Resting Blood Pressure", 50, 250, 120
                )

                chol = st.number_input(
                    "Cholesterol", 50, 700, 200
                )

                fbs = st.selectbox(
                    "Fasting Blood Sugar above 120", [0, 1]
                )

                restecg = st.selectbox(
                    "Resting ECG", [0, 1, 2]
                )

            with col2:

                thalach = st.number_input(
                    "Maximum Heart Rate", 50, 250, 150
                )

                exang = st.selectbox(
                    "Exercise Induced Angina", [0, 1]
                )

                oldpeak = st.number_input(
                    "Oldpeak", 0.0, 10.0, 1.0
                )

                slope = st.selectbox(
                    "ST Slope", [0, 1, 2]
                )

                ca = st.selectbox(
                    "Major Vessels", [0, 1, 2, 3, 4]
                )

                thal = st.selectbox(
                    "Thalassemia", [0, 1, 2, 3]
                )

            submit = st.form_submit_button(
                "Generate Prediction",
                use_container_width=True
            )

        if submit:

            input_data = {
                "age": age,
                "sex": 1 if sex == "Male" else 0,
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
            }

            make_prediction("Heart Disease", input_data)

    # ---------------------------------------------
    # KIDNEY DISEASE
    # ---------------------------------------------

    elif disease == "Kidney Disease":

        with st.form("kidney_form"):

            st.subheader("Kidney Health Information")

            col1, col2 = st.columns(2)

            with col1:

                age = st.number_input("Age", 1, 120, 50)

                bp = st.number_input(
                    "Blood Pressure", 40.0, 250.0, 80.0
                )

                sg = st.selectbox(
                    "Specific Gravity",
                    [1.005, 1.010, 1.015, 1.020, 1.025]
                )

                al = st.selectbox("Albumin", [0, 1, 2, 3, 4, 5])

                su = st.selectbox("Sugar", [0, 1, 2, 3, 4, 5])

                rbc = st.selectbox(
                    "Red Blood Cells", ["Normal", "Abnormal"]
                )

                pc = st.selectbox(
                    "Pus Cells", ["Normal", "Abnormal"]
                )

                pcc = st.selectbox(
                    "Pus Cell Clumps", ["Not Present", "Present"]
                )

                ba = st.selectbox(
                    "Bacteria", ["Not Present", "Present"]
                )

                bgr = st.number_input(
                    "Blood Glucose Random", 0.0, 500.0, 120.0
                )

                bu = st.number_input(
                    "Blood Urea", 0.0, 500.0, 40.0
                )

                sc = st.number_input(
                    "Serum Creatinine", 0.0, 50.0, 1.0
                )

            with col2:

                sod = st.number_input(
                    "Sodium", 0.0, 200.0, 135.0
                )

                pot = st.number_input(
                    "Potassium", 0.0, 20.0, 4.5
                )

                hemo = st.number_input(
                    "Haemoglobin", 0.0, 25.0, 14.0
                )

                pcv = st.number_input(
                    "Packed Cell Volume", 0.0, 80.0, 40.0
                )

                wbcc = st.number_input(
                    "White Blood Cell Count", 0.0, 30000.0, 8000.0
                )

                rbcc = st.number_input(
                    "Red Blood Cell Count", 0.0, 10.0, 4.5
                )

                htn = st.selectbox("Hypertension", ["No", "Yes"])

                dm = st.selectbox("Diabetes Mellitus", ["No", "Yes"])

                cad = st.selectbox(
                    "Coronary Artery Disease", ["No", "Yes"]
                )

                appet = st.selectbox("Appetite", ["Good", "Poor"])

                pe = st.selectbox("Pedal Edema", ["No", "Yes"])

                ane = st.selectbox("Anaemia", ["No", "Yes"])

            submit = st.form_submit_button(
                "Generate Prediction",
                use_container_width=True
            )

        if submit:

            input_data = {
                "age": age,
                "bp": bp,
                "sg": sg,
                "al": al,
                "su": su,
                "rbc": 1 if rbc == "Normal" else 0,
                "pc": 1 if pc == "Normal" else 0,
                "pcc": 1 if pcc == "Present" else 0,
                "ba": 1 if ba == "Present" else 0,
                "bgr": bgr,
                "bu": bu,
                "sc": sc,
                "sod": sod,
                "pot": pot,
                "hemo": hemo,
                "pcv": pcv,
                "wbcc": wbcc,
                "rbcc": rbcc,
                "htn": 1 if htn == "Yes" else 0,
                "dm": 1 if dm == "Yes" else 0,
                "cad": 1 if cad == "Yes" else 0,
                "appet": 1 if appet == "Good" else 0,
                "pe": 1 if pe == "Yes" else 0,
                "ane": 1 if ane == "Yes" else 0
            }

            make_prediction("Kidney Disease", input_data)

    # ---------------------------------------------
    # LIVER DISEASE
    # ---------------------------------------------

    elif disease == "Liver Disease":

        with st.form("liver_form"):

            st.subheader("Liver Health Information")

            col1, col2 = st.columns(2)

            with col1:

                age = st.number_input("Age", 1, 120, 45)

                gender = st.selectbox(
                    "Gender", ["Male", "Female"]
                )

                total_bilirubin = st.number_input(
                    "Total Bilirubin", min_value=0.0, value=1.0
                )

                direct_bilirubin = st.number_input(
                    "Direct Bilirubin", min_value=0.0, value=0.3
                )

                alkaline = st.number_input(
                    "Alkaline Phosphatase", min_value=0.0, value=200.0
                )

            with col2:

                alamine = st.number_input(
                    "Alamine Aminotransferase", min_value=0.0, value=30.0
                )

                aspartate = st.number_input(
                    "Aspartate Aminotransferase", min_value=0.0, value=35.0
                )

                total_proteins = st.number_input(
                    "Total Proteins", min_value=0.0, value=7.0
                )

                albumin = st.number_input(
                    "Albumin", min_value=0.0, value=3.5
                )

                ratio = st.number_input(
                    "Albumin and Globulin Ratio", min_value=0.0, value=1.0
                )

            submit = st.form_submit_button(
                "Generate Prediction",
                use_container_width=True
            )

        if submit:

            input_data = {
                "Age": age,
                "Gender": 1 if gender == "Male" else 0,
                "Total_Bilirubin": total_bilirubin,
                "Direct_Bilirubin": direct_bilirubin,
                "Alkaline_Phosphotase": alkaline,
                "Alamine_Aminotransferase": alamine,
                "Aspartate_Aminotransferase": aspartate,
                "Total_Proteins": total_proteins,
                "Albumin": albumin,
                "Albumin_and_Globulin_Ratio": ratio
            }

            make_prediction("Liver Disease", input_data)


# =====================================================
# 11. ABOUT PAGE
# =====================================================

elif st.session_state.page == "About":

    st.markdown("""
    <div class="section-label">ABOUT THE PLATFORM</div>

    <div class="section-title">
        About AI-Powered Early Disease Prediction
    </div>

    <div class="section-description">
        An intelligent platform exploring the use of
        machine learning in early disease risk assessment.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">

    <h4>Our Purpose</h4>

    <p>
    AI-Powered Early Disease Prediction is a healthcare-focused
    machine learning platform designed to explore how clinical
    measurements can be analysed to support early disease
    risk assessment.

    The platform brings together separate prediction models
    for diabetes, heart disease, kidney disease and liver disease.
    </p>

    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.subheader("Our Assessment Modules")

    for name, info in diseases.items():

        st.markdown(
            f"""
            <div class="info-card">
                <h4>{info['icon']} {name}</h4>
                <p>{info['description']}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")

    st.subheader("Artificial Intelligence and Healthcare")

    st.write("""
    Machine learning techniques can identify patterns in
    clinical datasets and generate predictions based on
    previously observed data.

    This project explores the application of supervised
    machine learning models to selected disease prediction
    tasks and provides an interface for entering clinical
    measurements and reviewing model outputs.
    """)

    st.info(
        "This platform is an academic project. It is not "
        "a substitute for clinical examination, diagnosis "
        "or treatment."
    )


# =====================================================
# 12. LOGIN PAGE
# =====================================================

elif st.session_state.page == "Login":

    left, center, right = st.columns([1, 1.4, 1])

    with center:

        st.markdown("""
        <div class="section-label">WELCOME BACK</div>

        <div class="section-title">
            Sign in to your account
        </div>

        <div class="section-description">
            Access your healthcare assessment platform.
        </div>
        """, unsafe_allow_html=True)

        with st.form("login_form"):

            email = st.text_input(
                "Email Address",
                placeholder="Enter your email address"
            )

            password = st.text_input(
                "Password",
                type="password",
                placeholder="Enter your password"
            )

            submit = st.form_submit_button(
                "Sign In",
                use_container_width=True
            )

        if submit:
            st.info(
                "The login interface is ready. Secure account "
                "authentication has not yet been connected."
            )

        st.write("Don't have an account?")

        if st.button("Create an Account", use_container_width=True):
            navigate("Register")
            st.rerun()


# =====================================================
# 13. REGISTER PAGE
# =====================================================

elif st.session_state.page == "Register":

    left, center, right = st.columns([1, 1.4, 1])

    with center:

        st.markdown("""
        <div class="section-label">GET STARTED</div>

        <div class="section-title">
            Create your account
        </div>

        <div class="section-description">
            Create an account to access the platform.
        </div>
        """, unsafe_allow_html=True)

        with st.form("register_form"):

            full_name = st.text_input(
                "Full Name",
                placeholder="Enter your full name"
            )

            email = st.text_input(
                "Email Address",
                placeholder="Enter your email address"
            )

            password = st.text_input(
                "Create Password",
                type="password",
                placeholder="Create a password"
            )

            confirm_password = st.text_input(
                "Confirm Password",
                type="password",
                placeholder="Confirm your password"
            )

            agree = st.checkbox(
                "I understand that this platform provides "
                "educational predictions, not medical diagnoses."
            )

            submit = st.form_submit_button(
                "Create Account",
                use_container_width=True
            )

        if submit:

            if not full_name or not email or not password:
                st.error("Please complete all required fields.")

            elif password != confirm_password:
                st.error("The passwords do not match.")

            elif not agree:
                st.error("Please acknowledge the platform's purpose.")

            else:
                st.info(
                    "The registration interface is ready. "
                    "Persistent account creation requires a "
                    "secure authentication service."
                )

        st.write("Already have an account?")

        if st.button("Sign In", use_container_width=True):
            navigate("Login")
            st.rerun()


# =====================================================
# 14. FOOTER
# =====================================================

st.write("")
st.write("")

st.markdown("""
<div class="footer">

<div style="font-weight:800;color:#244b6d;font-size:16px;">
✚ AI Disease Prediction
</div>

Clinical Intelligence Platform

<br>

An academic machine learning project exploring the use
of clinical data for early disease risk assessment.

<br><br>

This platform is intended for educational and decision-support
purposes only. It is not a medical diagnosis. Consult a
qualified healthcare professional for medical advice.

</div>
""", unsafe_allow_html=True)
