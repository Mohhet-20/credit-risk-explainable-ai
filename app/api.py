from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import joblib
import pandas as pd
from typing import Optional

# -----------------------------------
# LOAD MODEL PIPELINE (robust path)
# -----------------------------------

ROOT = Path(__file__).parent.parent
MODEL_PATH = ROOT / "models" / "credit_model_pipeline.pkl"

try:
    pipeline = joblib.load(MODEL_PATH)
except Exception as exc:
    pipeline = None
    _load_error = exc

# -----------------------------------
# CREATE FASTAPI APP
# -----------------------------------

app = FastAPI()


# -----------------------------------
# HOME ROUTE
# -----------------------------------

@app.get("/")
def home():
    return {"message": "Credit Risk API Running"}


# -----------------------------------
# Pydantic model for POST /predict
# -----------------------------------


class CreditRequest(BaseModel):
    Age: int
    Sex: str
    Job: int
    Housing: str
    Saving_accounts: str
    Checking_account: str
    Credit_amount: int
    Duration: int
    Purpose: str


def _build_df(payload: dict) -> pd.DataFrame:
    # map incoming keys to the column names used during training
    row = {
        "Age": payload["Age"],
        "Sex": payload["Sex"],
        "Job": payload["Job"],
        "Housing": payload["Housing"],
        "Saving accounts": payload["Saving_accounts"],
        "Checking account": payload["Checking_account"],
        "Credit amount": payload["Credit_amount"],
        "Duration": payload["Duration"],
        "Purpose": payload["Purpose"],
    }
    return pd.DataFrame([row])


def _predict_df(df: pd.DataFrame) -> dict:
    if pipeline is None:
        raise HTTPException(status_code=500, detail=f"Model not loaded: {_load_error}")
    pred = pipeline.predict(df)
    label = "High Risk" if int(pred[0]) == 1 else "Low Risk"
    return {"prediction": label, "raw_prediction": int(pred[0])}


# -----------------------------------
# PREDICTION ROUTES
# -----------------------------------


@app.get("/predict")
def predict_get(
    Age: int,
    Sex: str,
    Job: int,
    Housing: str,
    Saving_accounts: str,
    Checking_account: str,
    Credit_amount: int,
    Duration: int,
    Purpose: str,
):
    payload = {
        "Age": Age,
        "Sex": Sex,
        "Job": Job,
        "Housing": Housing,
        "Saving_accounts": Saving_accounts,
        "Checking_account": Checking_account,
        "Credit_amount": Credit_amount,
        "Duration": Duration,
        "Purpose": Purpose,
    }
    df = _build_df(payload)
    return _predict_df(df)


@app.post("/predict")
def predict_post(request: CreditRequest):
    df = _build_df(request.dict())
    return _predict_df(df)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.api:app", host="0.0.0.0", port=8000, reload=True)
