from pydantic import BaseModel, Field

class CustomerFeatures(BaseModel):
    CreditScore: int = Field(..., ge=300, le=850, description="Credit score between 300-850")
    Age: int = Field(..., ge=18, le=100, description="Customer age")
    Tenure: int = Field(..., ge=0, le=10, description="Years with bank")
    Balance: float = Field(..., ge=0, description="Account balance")
    NumOfProducts: int = Field(..., ge=1, le=4, description="Number of products")
    HasCrCard: int = Field(..., ge=0, le=1, description="Has credit card (0/1)")
    IsActiveMember: int = Field(..., ge=0, le=1, description="Is active member (0/1)")
    EstimatedSalary: float = Field(..., ge=0, description="Estimated salary")
    Geography_Germany: int = Field(..., ge=0, le=1, description="From Germany (0/1)")
    Geography_Spain: int = Field(..., ge=0, le=1, description="From Spain (0/1)")

    class Config:
        schema_extra = {
            "example": {
                "CreditScore": 650,
                "Age": 35,
                "Tenure": 5,
                "Balance": 50000.0,
                "NumOfProducts": 2,
                "HasCrCard": 1,
                "IsActiveMember": 1,
                "EstimatedSalary": 75000.0,
                "Geography_Germany": 0,
                "Geography_Spain": 1
            }
        }

class PredictionResponse(BaseModel):
    churn_probability: float = Field(..., description="Probability of churn (0-1)")
    prediction: int = Field(..., description="Binary prediction (0/1)")
    risk_level: str = Field(..., description="Risk level: Low/Medium/High")

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
