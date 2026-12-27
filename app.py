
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


def navigate(page):
    st.session_state.page = page


def select_disease(disease):
    st.session_state.selected_disease = disease
    st.session_state.page = "Assessment"


# =====================================================
# 3. PROFESSIONAL DESIGN
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background-color: #f8fbff;
    color: #193650;
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 1250px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

footer, #MainMenu {
    visibility: hidden;
}

.stButton > button {
    border-radius: 9px;
    font-weight: 600;
    min-height: 42px;
    border: 1px solid #d5e3ef;
    transition: 0.2s;
}

.stButton > button:hover {
    border-color: #2878b9;
    color: #2878b9;
}

/* Homepage hero */

.hero-container {
    background: linear-gradient(120deg, #eaf5ff, #f5faff);
    border: 1px solid #e0edf8;
    border-radius: 18px;
    padding: 55px 45px;
    margin-top: 15px;
    margin-bottom: 25px;
}

.hero-label {
    color: #2878b9;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero-title {
    color: #163652;
    font-size: 43px;
    font-weight: 800;
    line-height: 1.2;
}

.hero-description {
    color: #647b90;
    font-size: 16px;
    line-height: 1.8;
}

/* Section headings */

.section-label {
    color: #347db4;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

.section-title {
    color: #183650;
    font-size: 29px;
    font-weight: 800;
}

/* Disease cards */

.disease-card {
    background: white;
    border: 1px solid #e0eaf2;
    border-radius: 14px;
    padding: 22px;
    min-height: 190px;
    margin-bottom: 8px;
    box-shadow: 0 3px 12px rgba(20, 60, 90, 0.04);
}

.disease-icon {
    font-size: 34px;
}

.disease-title {
    color: #183650;
    font-size: 17px;
    font-weight: 700;
}

.disease-description {
    color: #718397;
    font-size: 12px;
    line-height: 1.7;
}

/* Information cards */

.info-card {
    background: white;
    border: 1px solid #e0eaf2;
    border-radius: 13px;
    padding: 22px;
    min-height: 135px;
}

.info-card h4 {
    color: #183650;
    font-size: 15px;
}

.info-card p {
    color: #718397;
    font-size: 12px;
    line-height: 1.7;
}

/* Assessment header */

.assessment-header {
    background: linear-gradient(120deg, #eaf5ff, #f7fbff);
    border: 1px solid #e0edf8;
    border-radius: 15px;
    padding: 28px;
    margin-bottom: 20px;
}

/* Forms */

[data-testid="stForm"] {
    background: white;
    border: 1px solid #e0eaf2;
    border-radius: 14px;
    padding: 22px;
}

[data-testid="stFormSubmitButton"] button {
    background: #2878b9;
    color: white;
    border: none;
    min-height: 46px;
}

[data-testid="stFormSubmitButton"] button:hover {
    background: #195f98;
    color: white;
}

/* Footer */

.footer-container {
    background: #eaf4fd;
    border-radius: 13px;
    padding: 25px;
    margin-top: 30px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. LOAD MODELS
# =====================================================

@st.cache_resource
def load_models():

    model_files = {
        "Diabetes": "diabetes_model.pkl",
        "Heart Disease": "heart_disease_model.pkl",
        "Kidney Disease": "kidney_disease_model.pkl",
        "Liver Disease": "liver_disease_model.pkl"
    }

    loaded = {}

    for disease, filename in model_files.items():

        if not os.path.exists(filename):
            raise FileNotFoundError(
                f"Model file not found: {filename}"
            )

        loaded[disease] = joblib.load(filename)

    return loaded


try:
    models = load_models()

except Exception as e:
    st.error("Unable to load the trained models.")
    st.code(str(e))
    st.stop()


# =====================================================
# 5. DISEASE INFORMATION
# =====================================================

diseases = {
    "Diabetes": {
        "icon": "🩸",
        "description": "Assess diabetes risk using glucose, BMI and other metabolic indicators."
    },

    "Heart Disease": {
        "icon": "❤️",
        "description": "Explore cardiovascular risk using clinical and cardiac measurements."
    },

    "Kidney Disease": {
        "icon": "🫘",
        "description": "Review kidney health using blood, urine and clinical measurements."
    },

    "Liver Disease": {
        "icon": "🩺",
        "description": "Evaluate liver health using enzyme levels and laboratory results."
    }
}


# =====================================================
# 6. NAVIGATION
# =====================================================

nav1, nav2, nav3, nav4, nav5, nav6 = st.columns(
    [2.7, 1, 1.6, 0.8, 0.8, 1.5]
)

with nav1:
    st.markdown("### ✚ AI Disease Prediction")
    st.caption("Clinical Intelligence Platform")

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
    if st.button("Register →", type="primary", use_container_width=True):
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

        if hasattr(model, "feature_names_in_"):

            expected = list(model.feature_names_in_)

            missing = [
                feature for feature in expected
                if feature not in input_df.columns
            ]

            if missing:
                st.error(
                    "Some required model features are missing: "
                    + ", ".join(missing)
                )
                return

            input_df = input_df[expected]

        prediction = model.predict(input_df)[0]

        st.divider()
        st.subheader("📊 Prediction Results")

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
            "This is an academic machine learning prediction, "
            "not a medical diagnosis. Consult a qualified "
            "healthcare professional for medical advice."
        )

    except Exception as e:

        st.error("Prediction could not be completed.")
        st.code(str(e))


# =====================================================
# 8. HOME PAGE
# =====================================================

if st.session_state.page == "Home":

    # FIXED HOMEPAGE HERO SECTION
    # HTML is written without indentation so it renders correctly.

    st.markdown(
        '<div class="hero-container">'
        '<div class="hero-label">'
        '✧ &nbsp; AI-POWERED HEALTHCARE'
        '</div>'
        '<br>'
        '<div class="hero-title">'
        'AI-Powered Early<br>'
        '<span style="color:#2878b9;">'
        'Disease Prediction'
        '</span>'
        '</div>'
        '<br>'
        '<div class="hero-description">'
        'An intelligent healthcare platform that analyses '
        'clinical information using machine learning to '
        'support early disease risk assessment.'
        '</div>'
        '</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns([1.3, 1.2, 2.5])

    with c1:
        if st.button(
            "＋ Start Health Assessment",
            type="primary",
            use_container_width=True
        ):
            navigate("Disease Prediction")
            st.rerun()

    with c2:
        if st.button(
            "Explore Assessments",
            use_container_width=True
        ):
            navigate("Disease Prediction")
            st.rerun()

    st.write("")
    st.write("")

    st.markdown(
        '<div class="section-label">CLINICAL ASSESSMENT</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">Explore Disease Predictions</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Choose a specialised assessment to get started."
    )

    columns = st.columns(4)

    for index, (name, info) in enumerate(diseases.items()):

        with columns[index]:

            st.markdown(
                f"""
                <div class="disease-card">
                    <div class="disease-icon">{info['icon']}</div>
                    <br>
                    <div class="disease-title">{name}</div>
                    <br>
                    <div class="disease-description">
                        {info['description']}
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

    st.markdown(
        '<div class="section-label">THE PROCESS</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">How the platform works</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "A guided process from clinical information to model output."
    )

    steps = [
        ("01", "Select an Assessment",
         "Choose the disease assessment you want to explore."),

        ("02", "Enter Clinical Information",
         "Provide the requested clinical measurements."),

        ("03", "AI Model Analysis",
         "The selected machine learning model processes the inputs."),

        ("04", "Review the Results",
         "View the prediction generated by the selected model.")
    ]

    step_columns = st.columns(4)

    for col, step in zip(step_columns, steps):

        with col:

            st.markdown(
                f"""
                <div class="info-card">
                    <div style="color:#2878b9;font-weight:800;">
                        {step[0]}
                    </div>
                    <br>
                    <h4>{step[1]}</h4>
                    <p>{step[2]}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.write("")
    st.write("")

    st.markdown(
        '<div class="section-label">PLATFORM HIGHLIGHTS</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">Designed around assessment</div>',
        unsafe_allow_html=True
    )

    features = [
        ("✧", "Machine Learning",
         "Explore predictions generated using trained machine learning models."),

        ("◇", "Multiple Assessments",
         "Access four separate disease assessment workflows."),

        ("▤", "Clinical Measurements",
         "Enter structured health information through guided forms."),

        ("◎", "Simple Navigation",
         "Move between the homepage, assessments and platform information."),

        ("▣", "Prediction Results",
         "Review the output generated from the submitted information."),

        ("⌕", "Academic Research",
         "Explore the application of supervised machine learning in healthcare.")
    ]

    for row in range(2):

        feature_columns = st.columns(3)

        for j in range(3):

            icon, title, description = features[row * 3 + j]

            with feature_columns[j]:

                st.markdown(
                    f"""
                    <div class="info-card">
                        <h4>{icon} &nbsp; {title}</h4>
                        <p>{description}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    st.write("")

    if st.button("Discover More About Us →"):
        navigate("About")
        st.rerun()


# =====================================================
# 9. DISEASE SELECTION PAGE
# =====================================================

elif st.session_state.page == "Disease Prediction":

    st.markdown(
        '<div class="section-label">CLINICAL ASSESSMENT</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">Choose Your Assessment</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Select a disease below to open its dedicated assessment form."
    )

    st.write("")

    columns = st.columns(2)

    for index, (name, info) in enumerate(diseases.items()):

        with columns[index % 2]:

            st.markdown(
                f"""
                <div class="disease-card">
                    <div class="disease-icon">{info['icon']}</div>
                    <br>
                    <div class="disease-title">{name} Prediction</div>
                    <br>
                    <div class="disease-description">
                        {info['description']}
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
# 10. ASSESSMENT PAGES
# =====================================================

elif st.session_state.page == "Assessment":

    disease = st.session_state.selected_disease

    st.markdown(
        f"""
        <div class="assessment-header">
            <h2>{diseases[disease]['icon']} {disease} Assessment</h2>
            <p>Enter the requested clinical information below.</p>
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

    st.markdown(
        '<div class="section-label">ABOUT THE PLATFORM</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">About Us</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.markdown("""
    <div class="info-card">
        <h4>Our Purpose</h4>
        <p>
        AI-Powered Early Disease Prediction is a healthcare-focused
        machine learning platform designed to explore how clinical
        measurements can support early disease risk assessment.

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

    st.subheader("Artificial Intelligence in Healthcare")

    st.write("""
    Machine learning techniques can identify patterns in clinical
    datasets and generate predictions based on previously observed
    information.

    This project explores supervised machine learning approaches
    for selected disease prediction tasks. Users can enter clinical
    measurements and review the resulting model outputs.
    """)

    st.info(
        "This platform is an academic project and is not a "
        "replacement for professional medical diagnosis."
    )


# =====================================================
# 12. LOGIN PAGE
# =====================================================

elif st.session_state.page == "Login":

    left, center, right = st.columns([1, 1.5, 1])

    with center:

        st.markdown(
            '<div class="section-label">WELCOME BACK</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-title">Sign In</div>',
            unsafe_allow_html=True
        )

        st.caption("Access your assessment platform.")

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

            submit = st.form_submit_button(
                "Sign In",
                use_container_width=True
            )

        if submit:

            st.info(
                "The login interface is ready. Secure "
                "authentication has not yet been connected."
            )

        st.write("Don't have an account?")

        if st.button("Create an Account"):
            navigate("Register")
            st.rerun()


# =====================================================
# 13. REGISTER PAGE
# =====================================================

elif st.session_state.page == "Register":

    left, center, right = st.columns([1, 1.5, 1])

    with center:

        st.markdown(
            '<div class="section-label">GET STARTED</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-title">Create Your Account</div>',
            unsafe_allow_html=True
        )

        st.caption("Create an account to access the platform.")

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
                st.error("Passwords do not match.")

            elif not agree:
                st.error("Please acknowledge the platform's purpose.")

            else:
                st.info(
                    "The registration interface is ready. "
                    "Persistent account creation requires a "
                    "secure authentication service."
                )

        st.write("Already have an account?")

        if st.button("Sign In"):
            navigate("Login")
            st.rerun()


# =====================================================
# 14. FOOTER
# =====================================================

st.divider()

st.markdown("### ✚ AI Disease Prediction")

st.caption(
    "Clinical Intelligence Platform | Academic Project"
)

st.caption(
    "This platform provides educational machine learning "
    "predictions and is not a substitute for professional "
    "medical advice or diagnosis."
)
