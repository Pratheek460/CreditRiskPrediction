import joblib
import pandas as pd

# Load model once when server starts
model = joblib.load("saved_models/credit_risk_model.pkl")


def predict_credit_risk(data):
    df = pd.DataFrame([data])

    prediction = model.predict(df)[0]

    probability = model.predict_proba(df)[0]

    approval_probability = float(probability[1])
    risk_probability = float(probability[0])

    return {
        "approved": bool(prediction),
        "approval_probability": round(approval_probability, 4),
        "risk_probability": round(risk_probability, 4),
    }