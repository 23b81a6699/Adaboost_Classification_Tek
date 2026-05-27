import streamlit as st
import pandas as pd
import joblib
import os

# ---------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------

st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="centered"
)

# ---------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------

st.markdown("""
<style>

.main {
    background: linear-gradient(to right, #141E30, #243B55);
}

.title {
    text-align: center;
    color: white;
    font-size: 42px;
    font-weight: bold;
    margin-bottom: 10px;
}

.subtitle {
    text-align: center;
    color: #dddddd;
    font-size: 18px;
    margin-bottom: 30px;
}

.stButton > button {
    width: 100%;
    background-color: #28a745;
    color: white;
    font-size: 20px;
    border-radius: 10px;
    height: 3em;
    border: none;
    transition: 0.3s;
}

.stButton > button:hover {
    background-color: #218838;
    color: white;
}

.result-success {
    background-color: #d4edda;
    color: #155724;
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    font-size: 30px;
    font-weight: bold;
    margin-top: 20px;
    box-shadow: 0px 0px 10px rgba(0,0,0,0.3);
}

.result-fail {
    background-color: #f8d7da;
    color: #721c24;
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    font-size: 30px;
    font-weight: bold;
    margin-top: 20px;
    box-shadow: 0px 0px 10px rgba(0,0,0,0.3);
}

.footer {
    text-align: center;
    color: white;
    margin-top: 40px;
    font-size: 16px;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(
    BASE_DIR,
    "models",
    "AdaBoost_Classifier.pkl"
)

model = joblib.load(model_path)

# ---------------------------------------------------
# TITLE SECTION
# ---------------------------------------------------

st.markdown(
    '<div class="title">🏦 Loan Approval Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Predict Loan Approval using AdaBoost Classification</div>',
    unsafe_allow_html=True
)

# ---------------------------------------------------
# USER INPUTS
# ---------------------------------------------------

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

married = st.selectbox(
    "Married",
    ["Yes", "No"]
)

dependents = st.selectbox(
    "Dependents",
    ["0", "1", "2", "3+"]
)

education = st.selectbox(
    "Education",
    ["Graduate", "Not Graduate"]
)

self_employed = st.selectbox(
    "Self Employed",
    ["Yes", "No"]
)

applicant_income = st.number_input(
    "Applicant Income",
    min_value=0,
    value=5000
)

coapplicant_income = st.number_input(
    "Coapplicant Income",
    min_value=0,
    value=0
)

loan_amount = st.number_input(
    "Loan Amount",
    min_value=0,
    value=120
)

loan_amount_term = st.number_input(
    "Loan Amount Term",
    min_value=0,
    value=360
)

credit_history = st.selectbox(
    "Credit History",
    [1.0, 0.0]
)

property_area = st.selectbox(
    "Property Area",
    ["Rural", "Semiurban", "Urban"]
)

# ---------------------------------------------------
# PREDICTION BUTTON
# ---------------------------------------------------

if st.button("Predict Loan Status"):

    # Encoding Gender
    gender = 1 if gender == "Male" else 0

    # Encoding Married
    married = 1 if married == "Yes" else 0

    # Encoding Dependents
    if dependents == "3+":
        dependents = 3
    else:
        dependents = int(dependents)

    # Encoding Education
    education = 1 if education == "Graduate" else 0

    # Encoding Self Employed
    self_employed = 1 if self_employed == "Yes" else 0

    # Property Area Encoding
    property_semiurban = 1 if property_area == "Semiurban" else 0
    property_urban = 1 if property_area == "Urban" else 0

    # Create DataFrame
    input_data = pd.DataFrame([[
        gender,
        married,
        dependents,
        education,
        self_employed,
        applicant_income,
        coapplicant_income,
        loan_amount,
        loan_amount_term,
        credit_history,
        property_semiurban,
        property_urban
    ]], columns=[
        'Gender',
        'Married',
        'Dependents',
        'Education',
        'Self_Employed',
        'ApplicantIncome',
        'CoapplicantIncome',
        'LoanAmount',
        'Loan_Amount_Term',
        'Credit_History',
        'Property_Area_Semiurban',
        'Property_Area_Urban'
    ])

    # Prediction
    prediction = model.predict(input_data)[0]

    # Output
    if prediction == 1:

        st.markdown(
            """
            <div class="result-success">
                ✅ Loan Approved
            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            """
            <div class="result-fail">
                ❌ Loan Rejected
            </div>
            """,
            unsafe_allow_html=True
        )

# ---------------------------------------------------
# FOOTER
# ---------------------------------------------------

st.markdown(
    """
    <div class="footer">
        Built with ❤️ using Streamlit and AdaBoost Classification
    </div>
    """,
    unsafe_allow_html=True
)