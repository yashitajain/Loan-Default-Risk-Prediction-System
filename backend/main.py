import joblib
import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


# Loan artifacts
BASE_DIR = Path(__file__).resolve().parents[1]
bundle = joblib.load(BASE_DIR / "models" / "pipeline.pkl")
model = bundle["model"]
scaler = bundle["scaler"]
features = bundle["features"]

client = OpenAI() if os.getenv("OPENAI_API_KEY") else None
app = FastAPI()


# Input schema
class Transaction(BaseModel):
    data: dict


def prepare_input(data_dict):
    df = pd.DataFrame([data_dict])
    df = df.reindex(columns=features, fill_value=0)
    df_scaled = scaler.transform(df)
    return df_scaled, df


def build_fallback_explanation(df_raw, probability, prediction):
    fields = df_raw.to_dict(orient="records")[0]
    risk_label = "risky" if prediction else "lower risk"
    return (
        f"The model scored this application as {risk_label} with a "
        f"{probability:.1%} default probability. Key inputs used were "
        f"loan amount log={fields.get('log_amount', 0):.2f}, interest rate="
        f"{fields.get('int_rate', 0):.2f}, and employment length="
        f"{fields.get('emp_length', 0):.1f}. Review higher probabilities "
        "before approval."
    )


def predict_explain(data_dict):
    X_scaled, df_raw = prepare_input(data_dict)

    prob = float(model.predict_proba(X_scaled)[0][1])
    pred = int(prob >= 0.2)

    # Build prompt
    prompt = f"""
    You are a fraud detection analyst.

    Transaction details:
    {df_raw.to_dict(orient='records')[0]}

    Fraud probability: {prob:.2f}
    Prediction: {"Fraud" if pred else "Legit"}

    Explain:
    - Why this transaction is risky or safe
    - Key contributing factors
    - Recommended action """

    explanation = build_fallback_explanation(df_raw, prob, pred)
    if client:
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
            )
            explanation = response.choices[0].message.content
        except Exception as exc:
            explanation = f"{explanation} AI explanation unavailable: {exc}"

    return {
        "prediction": pred,
        "probability": prob,
        "explanation": explanation
    }


@app.post("/predict")
def predict(transaction: Transaction):
    return predict_explain(transaction.data)
