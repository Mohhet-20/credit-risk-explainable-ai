import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

# -----------------------------------
# Load pipeline saved by src/training.py
# -----------------------------------

ROOT = Path(__file__).parent.parent
PIPELINE_PATH = ROOT / "models" / "credit_model_pipeline.pkl"

try:
    pipeline = joblib.load(PIPELINE_PATH)
except Exception as e:
    pipeline = None
    load_error = e


st.title("Credit Risk Prediction System")
st.write("Enter customer details below")

# Numeric inputs
age = st.number_input("Age", min_value=18, max_value=100, value=30)
job = st.number_input("Job (numeric)", min_value=0, max_value=10, value=1)
credit_amount = st.number_input("Credit amount", min_value=0, value=1000)
duration = st.number_input("Duration (months)", min_value=1, value=12)

# Categorical inputs (free text to match training values)
sex = st.selectbox("Sex", options=["male", "female", "m", "f", "unknown"], index=0)
housing = st.selectbox("Housing", options=["own", "rent", "for free", "unknown"], index=0)
saving_accounts = st.selectbox(
    "Saving accounts",
    options=["little", "moderate", "quite rich", "rich", "unknown"],
    index=0,
)
checking_account = st.selectbox(
    "Checking account",
    options=["little", "moderate", "rich", "unknown"],
    index=0,
)
purpose = st.text_input("Purpose", value="car")


def build_input_df():
    return pd.DataFrame(
        [
            {
                "Age": int(age),
                "Sex": sex,
                "Job": int(job),
                "Housing": housing,
                "Saving accounts": saving_accounts,
                "Checking account": checking_account,
                "Credit amount": int(credit_amount),
                "Duration": int(duration),
                "Purpose": purpose,
            }
        ]
    )


if st.button("Predict Risk"):
    if pipeline is None:
        st.error(f"Model not loaded: {load_error}")
    else:
        df = build_input_df()
        pred = pipeline.predict(df)
        label = "High Credit Risk" if int(pred[0]) == 1 else "Low Credit Risk"
        if int(pred[0]) == 1:
            st.error(label)
        else:
            st.success(label)
