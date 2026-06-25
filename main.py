from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import CreditRequest
from app.predictor import predict_credit_risk

app = FastAPI(title="Credit Risk Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"message": "Credit Risk Prediction API Running"}

@app.post("/predict")
def predict(request: CreditRequest):
    return predict_credit_risk(request.model_dump())