from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator
from typing import Literal
import pandas as pd
from pathlib import Path
import joblib
from contextlib import asynccontextmanager
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

STATIC_DIR = Path(__file__).resolve().parent / "static"

ml_model = {}  #{"model":"credit_risk_model.pkl"}

# Create A LifeSpan
@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_model['model'] = joblib.load('credit_risk_model.pkl')
    ml_model['threshold'] = joblib.load('best_threshold.pkl')

    yield
    ml_model.clear()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For development/testing
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

#The only columns that user will see and provide inputs.
class LoanApplication(BaseModel):  #Pydantic Model (Validation)
    # Numerical features
    person_age : int = Field(gt=0, le=100)
    person_income : float = Field(gt=0)
    person_emp_length : float = Field(gt=0)
    loan_amnt : float = Field(gt=0)
    loan_int_rate : float = Field(gt=0, le=100)
    loan_percent_income : float = Field(gt=0, le=1)
    cb_person_cred_hist_length : int = Field(ge = 0)

    # Categorical Features
    person_home_ownership : Literal["RENT", "OWN", "MORTGAGE", "OTHER"]
    loan_intent : Literal["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]
    loan_grade : Literal["A", "B", "C", "D", "E", "F", "G"]
    cb_person_default_on_file : Literal["Y", "N"]

    # Use validator for more appropiate data
    @field_validator("person_age")
    @classmethod
    def validate_age(cls, value):
        if value < 18:
            raise ValueError("Applicant must be at least 18 years old")
        return value

    @field_validator("person_emp_length")
    @classmethod
    def validate_emp_length(cls, value):
        if value > 60:
            raise ValueError("Employment length seems invalid")
        return value

class HealthResponse(BaseModel):
    status: str
    message: str

class PredictionResponse(BaseModel):
    default_probability: float
    default_prediction: int
    threshold: float
    Result: str


# API endpoints of this model
@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")

@app.get("/health", response_model=HealthResponse)
def health():
    return {"status": "OK", "message": "Loan Default Prediction API is running"}

@app.post('/predict', response_model=PredictionResponse)
def predict(data: LoanApplication):
    input_df = pd.DataFrame([data.model_dump()])

    probability = ml_model['model'].predict_proba(input_df)[:, 1][0]  #[[0.25, 0.75]]->[0.75]->0.75

    prediction = int(probability >= ml_model["threshold"])  #return 1 else 0

    return {
        "default_probability": probability,
        "default_prediction": prediction,
        "threshold": ml_model["threshold"],
        "Result": "High Risk" if prediction == 1 else "Low Risk"
    }

# app.mount("/", StaticFiles(directory="static", html=True), name="static")