
import streamlit as st
import pandas as pd
import joblib
import os

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI-Powered Early Disease Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================================================
# BLUE + BABY PINK DESIGN
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #F5F9FF;
    color: #183153;
}

header {
    background: transparent !important;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* Main headings */

h1, h2, h3 {
    color: #173B67;
}

p, label, .stMarkdown {
    color: #405775;
}

/* Buttons */

.stButton > button {
    background: linear-gradient(135deg, #2878C8, #17549A);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.55rem 1.2rem;
    font-weight: 600;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #17549A, #103D72);
    color: white;
    border: none;
    transform: translateY(-2px);
}

/* Form buttons */

.stFormSubmitButton > button {
    background: linear-gradient(135deg, #2878C8, #17549A);
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: 600;
}

/* Input fields */

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    border-radius: 9px;
}

/* Containers */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: white;
    border: 1px solid #DCE9F8;
    border-radius: 15px;
}

/* Captions */

.stCaption {
    color: #6482A5;
}

/* Info and warning boxes */

div[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Dividers */

hr {
    border-color: #DCE9F8;
}

/* Footer */

.footer {
    text-align: center;
    padding: 25px 10px;
    color: #7890AA;
    font-size: 13px;
}

/* Small decorative accent */

.pink-accent {
    color: #D77DA7;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# SESSION STATE
# =========================================================

if "page" not in st.session_state:
    st.session_state.page = "Home"

if "selected_disease" not in st.session_state:
    st.session_state.selected_disease = "Diabetes"


def navigate(page):
    st.session_state.page = page
    st.rerun()


def select_disease(disease):
    st.session_state.selected_disease = disease
    st.session_state.page = "Disease Prediction"
    st.rerun()


# =========================================================
# LOAD TRAINED MODELS
# =========================================================

@st.cache_resource
def load_models():

    model_files = {
        "Diabetes": "diabetes_model.pkl",
        "Heart Disease": "heart_disease_model.pkl",
        "Kidney Disease": "kidney_disease_model.pkl",
        "Liver Disease": "liver_disease_model.pkl"
    }

    loaded_models = {}

    for disease, filename in model_files.items():

        if os.path.exists(filename):
            try:
                loaded_models[disease] = joblib.load(filename)
            except Exception as error:
                st.error(
                    f"Could not load {disease} model: {error}"
                )
        else:
            st.error(
                f"Model file not found: {filename}"
            )

    return loaded_models


models = load_models()


# =========================================================
# PREDICTION FUNCTION
# =========================================================

def make_prediction(disease, input_data):

    if disease not in models:
        st.error(
            f"The {disease} model is currently unavailable."
        )
        return

    model = models[disease]

    try:

        input_df = pd.DataFrame([input_data])

        # Match the feature order used during model training
        if hasattr(model, "feature_names_in_"):

            expected_features = list(model.feature_names_in_)

            missing_features = [
                feature for feature in expected_features
                if feature not in input_df.columns
            ]

            if missing_features:
                st.error(
                    "Missing model features: "
                    + ", ".join(missing_features)
                )
                return

            input_df = input_df[expected_features]

        prediction = model.predict(input_df)[0]

        st.divider()
        st.subheader("Prediction Result")

        if int(prediction) == 1:

            st.error(
                "The model indicates a potential risk. "
                "Please consult a qualified healthcare professional."
            )

        else:

            st.success(
                "The model did not identify a positive risk "
                "for this assessment."
            )

        # Display probability when supported by the model
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_df)[0]

            positive_probability = float(probabilities[-1]) * 100

            st.write(
                f"Model-estimated positive-class probability: "
                f"**{positive_probability:.2f}%**"
            )

        st.caption(
            "This result is generated by a machine learning model. "
            "It is not a medical diagnosis or a substitute for "
            "professional medical advice."
        )

    except Exception as error:

        st.error(
            "The prediction could not be completed. "
            "Please check the input values and model compatibility."
        )

        st.caption(f"Technical details: {error}")


# =========================================================
# NAVIGATION BAR
# =========================================================

st.markdown("## 🩺 AI Disease Prediction")

st.caption(
    "Clinical Intelligence Platform"
)

nav1, nav2, nav3, nav4, nav5 = st.columns(5)

with nav1:
    if st.button("Home", use_container_width=True):
        navigate("Home")

with nav2:
    if st.button("Disease Prediction", use_container_width=True):
        navigate("Disease Prediction")

with nav3:
    if st.button("About", use_container_width=True):
        navigate("About")

with nav4:
    if st.button("Login", use_container_width=True):
        navigate("Login")

with nav5:
    if st.button("Register", use_container_width=True):
        navigate("Register")

st.divider()


# =========================================================
# HOME PAGE
# =========================================================

if st.session_state.page == "Home":

    st.caption("✧  AI-POWERED HEALTHCARE")

    st.title("AI-Powered Early")

    st.header("Disease Prediction")

    st.write(
        "An intelligent healthcare platform that analyses "
        "clinical information using machine learning to "
        "support early disease risk assessment."
    )

    st.write("")

    col1, col2 = st.columns([1, 1])

    with col1:

        if st.button(
            "Explore Disease Prediction →",
            use_container_width=True
        ):
            navigate("Disease Prediction")

    with col2:

        if st.button(
            "Learn About the Platform",
            use_container_width=True
        ):
            navigate("About")

    st.write("")
    st.divider()

    # Platform introduction

    st.subheader("Intelligent Healthcare Assessment")

    st.write(
        "The platform uses trained machine learning models "
        "to analyse selected clinical indicators and provide "
        "preliminary disease risk predictions."
    )

    st.write("")

    # Disease cards

    st.subheader("Explore Disease Assessments")

    st.write(
        "Select a disease below to open its dedicated assessment form."
    )

    c1, c2 = st.columns(2)

    with c1:

        with st.container(border=True):

            st.markdown("### 🩸 Diabetes")

            st.write(
                "Assess potential diabetes risk using "
                "glucose levels and other clinical measurements."
            )

            if st.button(
                "Assess Diabetes →",
                key="home_diabetes",
                use_container_width=True
            ):
                select_disease("Diabetes")

        with st.container(border=True):

            st.markdown("### ❤️ Heart Disease")

            st.write(
                "Evaluate heart disease risk using "
                "selected cardiovascular health indicators."
            )

            if st.button(
                "Assess Heart Disease →",
                key="home_heart",
                use_container_width=True
            ):
                select_disease("Heart Disease")

    with c2:

        with st.container(border=True):

            st.markdown("### 🧪 Kidney Disease")

            st.write(
                "Evaluate potential kidney disease risk "
                "using relevant laboratory and clinical values."
            )

            if st.button(
                "Assess Kidney Disease →",
                key="home_kidney",
                use_container_width=True
            ):
                select_disease("Kidney Disease")

        with st.container(border=True):

            st.markdown("### 🩺 Liver Disease")

            st.write(
                "Assess potential liver disease risk "
                "using selected blood test measurements."
            )

            if st.button(
                "Assess Liver Disease →",
                key="home_liver",
                use_container_width=True
            ):
                select_disease("Liver Disease")

    st.divider()

    # How it works

    st.subheader("How the Platform Works")

    step1, step2, step3 = st.columns(3)

    with step1:
        st.markdown("### 01")
        st.markdown("**Enter Clinical Data**")
        st.write(
            "Provide the requested clinical measurements "
            "in the selected assessment form."
        )

    with step2:
        st.markdown("### 02")
        st.markdown("**AI Model Analysis**")
        st.write(
            "The relevant trained machine learning model "
            "processes the submitted information."
        )

    with step3:
        st.markdown("### 03")
        st.markdown("**View Prediction**")
        st.write(
            "Review the model output and its "
            "risk-assessment information."
        )

    st.divider()

    # Platform highlights

    st.subheader("Platform Highlights")

    h1, h2, h3 = st.columns(3)

    with h1:
        st.markdown("**Four Disease Models**")
        st.write(
            "Dedicated machine learning models "
            "for four disease assessments."
        )

    with h2:
        st.markdown("**Data-Driven Assessment**")
        st.write(
            "Predictions are generated from "
            "clinical input measurements."
        )

    with h3:
        st.markdown("**Accessible Web Platform**")
        st.write(
            "A straightforward interface for "
            "entering data and viewing results."
        )


# =========================================================
# DISEASE PREDICTION PAGE
# =========================================================

elif st.session_state.page == "Disease Prediction":

    st.title("Disease Prediction")

    st.write(
        "Choose a disease assessment and enter the required "
        "clinical information to generate a machine learning prediction."
    )

    disease_options = [
        "Diabetes",
        "Heart Disease",
        "Kidney Disease",
        "Liver Disease"
    ]

    selected = st.selectbox(
        "Select Disease",
        disease_options,
        index=disease_options.index(
            st.session_state.selected_disease
        )
    )

    st.session_state.selected_disease = selected

    st.divider()

    # -----------------------------------------------------
    # DIABETES FORM
    # -----------------------------------------------------

    if selected == "Diabetes":

        st.subheader("Diabetes Risk Assessment")

        st.write(
            "Enter the following clinical measurements."
        )

        with st.form("diabetes_form"):

            c1, c2 = st.columns(2)

            with c1:

                pregnancies = st.number_input(
                    "Pregnancies",
                    min_value=0,
                    max_value=20,
                    value=0
                )

                glucose = st.number_input(
                    "Glucose",
                    min_value=0.0,
                    value=120.0
                )

                blood_pressure = st.number_input(
                    "Blood Pressure",
                    min_value=0.0,
                    value=70.0
                )

                skin_thickness = st.number_input(
                    "Skin Thickness",
                    min_value=0.0,
                    value=20.0
                )

            with c2:

                insulin = st.number_input(
                    "Insulin",
                    min_value=0.0,
                    value=80.0
                )

                bmi = st.number_input(
                    "BMI",
                    min_value=0.0,
                    value=25.0
                )

                diabetes_pedigree = st.number_input(
                    "Diabetes Pedigree Function",
                    min_value=0.0,
                    value=0.5
                )

                age = st.number_input(
                    "Age",
                    min_value=1,
                    max_value=120,
                    value=30
                )

            submitted = st.form_submit_button(
                "Generate Diabetes Prediction",
                use_container_width=True
            )

        if submitted:

            input_data = {
                "Pregnancies": pregnancies,
                "Glucose": glucose,
                "BloodPressure": blood_pressure,
                "SkinThickness": skin_thickness,
                "Insulin": insulin,
                "BMI": bmi,
                "DiabetesPedigreeFunction": diabetes_pedigree,
                "Age": age
            }

            make_prediction("Diabetes", input_data)

    # -----------------------------------------------------
    # HEART DISEASE FORM
    # -----------------------------------------------------

    elif selected == "Heart Disease":

        st.subheader("Heart Disease Risk Assessment")

        st.write(
            "Enter the requested cardiovascular health indicators."
        )

        with st.form("heart_form"):

            c1, c2 = st.columns(2)

            with c1:

                age = st.number_input(
                    "Age",
                    min_value=1,
                    max_value=120,
                    value=45,
                    key="heart_age"
                )

                sex = st.selectbox(
                    "Sex",
                    [0, 1],
                    format_func=lambda x:
                    "Female (0)" if x == 0 else "Male (1)"
                )

                cp = st.selectbox(
                    "Chest Pain Type (0–3)",
                    [0, 1, 2, 3]
                )

                trestbps = st.number_input(
                    "Resting Blood Pressure",
                    min_value=0,
                    value=120
                )

                chol = st.number_input(
                    "Serum Cholesterol",
                    min_value=0,
                    value=200
                )

                fbs = st.selectbox(
                    "Fasting Blood Sugar > 120 mg/dl",
                    [0, 1]
                )

                restecg = st.selectbox(
                    "Resting ECG Results",
                    [0, 1, 2]
                )

            with c2:

                thalach = st.number_input(
                    "Maximum Heart Rate Achieved",
                    min_value=0,
                    value=150
                )

                exang = st.selectbox(
                    "Exercise-Induced Angina",
                    [0, 1]
                )

                oldpeak = st.number_input(
                    "ST Depression (Oldpeak)",
                    min_value=0.0,
                    value=1.0
                )

                slope = st.selectbox(
                    "Slope of Peak Exercise ST Segment",
                    [0, 1, 2]
                )

                ca = st.selectbox(
                    "Number of Major Vessels (0–4)",
                    [0, 1, 2, 3, 4]
                )

                thal = st.selectbox(
                    "Thalassemia",
                    [0, 1, 2, 3]
                )

            submitted = st.form_submit_button(
                "Generate Heart Disease Prediction",
                use_container_width=True
            )

        if submitted:

            input_data = {
                "age": age,
                "sex": sex,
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

    # -----------------------------------------------------
    # KIDNEY DISEASE FORM
    # -----------------------------------------------------

    elif selected == "Kidney Disease":

        st.subheader("Kidney Disease Risk Assessment")

        st.write(
            "Enter the clinical and laboratory measurements "
            "required for the kidney disease model."
        )

        with st.form("kidney_form"):

            c1, c2 = st.columns(2)

            with c1:

                age = st.number_input(
                    "Age",
                    min_value=1,
                    max_value=120,
                    value=45,
                    key="kidney_age"
                )

                bp = st.number_input(
                    "Blood Pressure",
                    min_value=0.0,
                    value=80.0
                )

                sg = st.selectbox(
                    "Specific Gravity",
                    [1.005, 1.010, 1.015, 1.020, 1.025]
                )

                al = st.selectbox(
                    "Albumin",
                    [0, 1, 2, 3, 4, 5]
                )

                su = st.selectbox(
                    "Sugar",
                    [0, 1, 2, 3, 4, 5]
                )

                rbc = st.selectbox(
                    "Red Blood Cells",
                    ["normal", "abnormal"]
                )

                pc = st.selectbox(
                    "Pus Cell",
                    ["normal", "abnormal"]
                )

                pcc = st.selectbox(
                    "Pus Cell Clumps",
                    ["notpresent", "present"]
                )

                ba = st.selectbox(
                    "Bacteria",
                    ["notpresent", "present"]
                )

                bgr = st.number_input(
                    "Blood Glucose Random",
                    min_value=0.0,
                    value=120.0
                )

                bu = st.number_input(
                    "Blood Urea",
                    min_value=0.0,
                    value=40.0
                )

                sc = st.number_input(
                    "Serum Creatinine",
                    min_value=0.0,
                    value=1.2
                )

            with c2:

                sod = st.number_input(
                    "Sodium",
                    min_value=0.0,
                    value=135.0
                )

                pot = st.number_input(
                    "Potassium",
                    min_value=0.0,
                    value=4.5
                )

                hemo = st.number_input(
                    "Hemoglobin",
                    min_value=0.0,
                    value=13.0
                )

                pcv = st.number_input(
                    "Packed Cell Volume",
                    min_value=0.0,
                    value=40.0
                )

                wbcc = st.number_input(
                    "White Blood Cell Count",
                    min_value=0.0,
                    value=8000.0
                )

                rbcc = st.number_input(
                    "Red Blood Cell Count",
                    min_value=0.0,
                    value=5.0
                )

                htn = st.selectbox(
                    "Hypertension",
                    ["no", "yes"]
                )

                dm = st.selectbox(
                    "Diabetes Mellitus",
                    ["no", "yes"]
                )

                cad = st.selectbox(
                    "Coronary Artery Disease",
                    ["no", "yes"]
                )

                appet = st.selectbox(
                    "Appetite",
                    ["good", "poor"]
                )

                pe = st.selectbox(
                    "Pedal Edema",
                    ["no", "yes"]
                )

                ane = st.selectbox(
                    "Anemia",
                    ["no", "yes"]
                )

            submitted = st.form_submit_button(
                "Generate Kidney Disease Prediction",
                use_container_width=True
            )

        if submitted:

            input_data = {
                "age": age,
                "bp": bp,
                "sg": sg,
                "al": al,
                "su": su,
                "rbc": rbc,
                "pc": pc,
                "pcc": pcc,
                "ba": ba,
                "bgr": bgr,
                "bu": bu,
                "sc": sc,
                "sod": sod,
                "pot": pot,
                "hemo": hemo,
                "pcv": pcv,
                "wbcc": wbcc,
                "rbcc": rbcc,
                "htn": htn,
                "dm": dm,
                "cad": cad,
                "appet": appet,
                "pe": pe,
                "ane": ane
            }

            make_prediction("Kidney Disease", input_data)

    # -----------------------------------------------------
    # LIVER DISEASE FORM
    # -----------------------------------------------------

    elif selected == "Liver Disease":

        st.subheader("Liver Disease Risk Assessment")

        st.write(
            "Enter the requested liver function and blood test values."
        )

        with st.form("liver_form"):

            c1, c2 = st.columns(2)

            with c1:

                age = st.number_input(
                    "Age",
                    min_value=1,
                    max_value=120,
                    value=35,
                    key="liver_age"
                )

                gender = st.selectbox(
                    "Gender",
                    ["Male", "Female"]
                )

                total_bilirubin = st.number_input(
                    "Total Bilirubin",
                    min_value=0.0,
                    value=1.0
                )

                direct_bilirubin = st.number_input(
                    "Direct Bilirubin",
                    min_value=0.0,
                    value=0.3
                )

                alkaline_phosphotase = st.number_input(
                    "Alkaline Phosphotase",
                    min_value=0.0,
                    value=200.0
                )

            with c2:

                alamine_aminotransferase = st.number_input(
                    "Alamine Aminotransferase",
                    min_value=0.0,
                    value=30.0
                )

                aspartate_aminotransferase = st.number_input(
                    "Aspartate Aminotransferase",
                    min_value=0.0,
                    value=35.0
                )

                total_proteins = st.number_input(
                    "Total Proteins",
                    min_value=0.0,
                    value=6.5
                )

                albumin = st.number_input(
                    "Albumin",
                    min_value=0.0,
                    value=3.5
                )

                albumin_globulin_ratio = st.number_input(
                    "Albumin and Globulin Ratio",
                    min_value=0.0,
                    value=1.0
                )

            submitted = st.form_submit_button(
                "Generate Liver Disease Prediction",
                use_container_width=True
            )

        if submitted:

            input_data = {
                "Age": age,
                "Gender": gender,
                "Total_Bilirubin": total_bilirubin,
                "Direct_Bilirubin": direct_bilirubin,
                "Alkaline_Phosphotase": alkaline_phosphotase,
                "Alamine_Aminotransferase": alamine_aminotransferase,
                "Aspartate_Aminotransferase": aspartate_aminotransferase,
                "Total_Proteins": total_proteins,
                "Albumin": albumin,
                "Albumin_and_Globulin_Ratio": albumin_globulin_ratio
            }

            make_prediction("Liver Disease", input_data)


# =========================================================
# ABOUT PAGE
# =========================================================

elif st.session_state.page == "About":

    st.title("About the Platform")

    st.write(
        "AI-Powered Early Disease Prediction is a machine "
        "learning-based web platform designed to support "
        "preliminary disease risk assessment."
    )

    st.divider()

    st.subheader("Project Overview")

    st.write(
        "The project applies supervised machine learning "
        "techniques to clinical datasets to develop predictive "
        "models for selected diseases."
    )

    st.write(
        "Users can enter relevant clinical measurements "
        "through dedicated assessment forms. The platform "
        "then uses the corresponding trained model to generate "
        "a prediction."
    )

    st.divider()

    st.subheader("Disease Areas")

    st.markdown("""
    - **Diabetes:** Uses clinical measurements such as glucose,
      BMI and blood pressure.
    - **Heart Disease:** Uses cardiovascular indicators and
      related clinical measurements.
    - **Kidney Disease:** Uses laboratory measurements and
      clinical indicators.
    - **Liver Disease:** Uses liver function and blood test
      measurements.
    """)

    st.divider()

    st.subheader("Technology Used")

    t1, t2 = st.columns(2)

    with t1:
        st.markdown("**Python**")
        st.write("Programming language used for model development.")

        st.markdown("**Scikit-learn**")
        st.write("Machine learning model training and prediction.")

        st.markdown("**Pandas**")
        st.write("Dataset handling and data processing.")

    with t2:
        st.markdown("**Google Colab**")
        st.write("Cloud-based model development environment.")

        st.markdown("**Streamlit**")
        st.write("Interactive web application framework.")

        st.markdown("**GitHub**")
        st.write("Project code and model file repository.")

    st.divider()

    st.info(
        "This platform is developed for educational and "
        "research purposes. Its predictions are not medical "
        "diagnoses."
    )


# =========================================================
# LOGIN PAGE
# =========================================================

elif st.session_state.page == "Login":

    st.title("Welcome Back")

    st.write(
        "Sign-in interface for the AI Disease Prediction platform."
    )

    with st.container(border=True):

        st.subheader("Login")

        with st.form("login_form"):

            email = st.text_input(
                "Email Address",
                placeholder="Enter your email"
            )

            password = st.text_input(
                "Password",
                type="password",
                placeholder="Enter your password"
            )

            submitted = st.form_submit_button(
                "Login",
                use_container_width=True
            )

        if submitted:

            st.info(
                "The login interface is displayed, but account "
                "authentication has not yet been connected."
            )

    st.write("")

    if st.button("Don't have an account? Register"):

        navigate("Register")


# =========================================================
# REGISTER PAGE
# =========================================================

elif st.session_state.page == "Register":

    st.title("Create an Account")

    st.write(
        "Registration interface for the AI Disease Prediction platform."
    )

    with st.container(border=True):

        st.subheader("Register")

        with st.form("register_form"):

            full_name = st.text_input(
                "Full Name",
                placeholder="Enter your full name"
            )

            email = st.text_input(
                "Email Address",
                placeholder="Enter your email"
            )

            password = st.text_input(
                "Password",
                type="password",
                placeholder="Create a password"
            )

            confirm_password = st.text_input(
                "Confirm Password",
                type="password",
                placeholder="Confirm your password"
            )

            submitted = st.form_submit_button(
                "Create Account",
                use_container_width=True
            )

        if submitted:

            if not full_name or not email or not password:
                st.warning(
                    "Please complete all required fields."
                )

            elif password != confirm_password:
                st.error(
                    "The passwords do not match."
                )

            else:
                st.info(
                    "The registration interface is displayed, "
                    "but account creation and authentication "
                    "have not yet been connected."
                )

    st.write("")

    if st.button("Already have an account? Login"):

        navigate("Login")


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        AI-Powered Early Disease Prediction
        <br>
        Machine Learning-Based Clinical Risk Assessment
        <br><br>
        For educational and research purposes only.
        Not a substitute for professional medical advice.
    </div>
    """,
    unsafe_allow_html=True
)
