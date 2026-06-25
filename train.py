import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
)

from sklearn.linear_model import LogisticRegression

from sklearn.calibration import CalibratedClassifierCV

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
)

# -----------------------------------
# Create folders if not present
# -----------------------------------

print("TRAIN.PY IS RUNNING")

os.makedirs("saved_models", exist_ok=True)
os.makedirs("data", exist_ok=True)

# -----------------------------------
# Generate Synthetic Credit Dataset
# -----------------------------------

np.random.seed(42)

n_samples = 10000

age = np.random.randint(21, 70, n_samples)

income = np.random.randint(20000, 250000, n_samples)

employment_years = np.random.randint(0, 40, n_samples)

credit_score = np.random.randint(300, 850, n_samples)

existing_loans = np.random.randint(0, 6, n_samples)

debt_ratio = np.random.uniform(0.05, 0.95, n_samples)

loan_amount = np.random.randint(5000, 800000, n_samples)

loan_term = np.random.randint(1, 30, n_samples)

property_value = np.random.randint(50000, 1500000, n_samples)

previous_defaults = np.random.randint(0, 3, n_samples)

# -----------------------------------
# Risk Formula (Synthetic Ground Truth)
# -----------------------------------

risk_score = (
    (credit_score < 550) * 4
    + (income < 50000) * 2
    + (employment_years < 2) * 2
    + (debt_ratio > 0.6) * 3
    + (existing_loans > 3) * 2
    + (loan_amount > income * 4) * 3
    + (previous_defaults > 0) * 4
)

approved = (risk_score < 6).astype(int)

# -----------------------------------
# Create DataFrame
# -----------------------------------

df = pd.DataFrame(
    {
        "age": age,
        "income": income,
        "employment_years": employment_years,
        "credit_score": credit_score,
        "existing_loans": existing_loans,
        "debt_ratio": debt_ratio,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "property_value": property_value,
        "previous_defaults": previous_defaults,
        "approved": approved,
    }
)

# -----------------------------------
# Save Dataset
# -----------------------------------

df.to_csv("data/credit_data.csv", index=False)

print("Dataset saved to data/credit_data.csv")

# -----------------------------------
# Split Features and Target
# -----------------------------------

X = df.drop(columns=["approved"])

y = df["approved"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

# -----------------------------------
# Base Models
# -----------------------------------

rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
)

gb = GradientBoostingClassifier(
    random_state=42,
)

lr = LogisticRegression(
    max_iter=1000,
    random_state=42,
)

# -----------------------------------
# Ensemble Voting Classifier
# -----------------------------------

ensemble = VotingClassifier(
    estimators=[
        ("rf", rf),
        ("gb", gb),
        ("lr", lr),
    ],
    voting="soft",
)

# -----------------------------------
# Train Ensemble
# -----------------------------------

print("\nTraining Ensemble Model...")

ensemble.fit(X_train, y_train)

# -----------------------------------
# Probability Calibration
# -----------------------------------

print("Calibrating Probabilities...")

calibrated_model = CalibratedClassifierCV(
    estimator=ensemble,
    method="sigmoid",
    cv=5,
)

calibrated_model.fit(X_train, y_train)

# -----------------------------------
# Evaluation
# -----------------------------------

predictions = calibrated_model.predict(X_test)

probabilities = calibrated_model.predict_proba(X_test)[:, 1]

print("\nAccuracy:")
print(f"{accuracy_score(y_test, predictions):.4f}")

print("\nROC AUC:")
print(f"{roc_auc_score(y_test, probabilities):.4f}")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# -----------------------------------
# Save Model
# -----------------------------------

joblib.dump(
    calibrated_model,
    "saved_models/credit_risk_model.pkl",
)

print("\nModel saved successfully!")
print("Saved to: saved_models/credit_risk_model.pkl")