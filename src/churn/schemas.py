"""Request and response shapes for the churn API: bad input is stopped here, before it reaches the model."""
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.churn.features import CATEGORICAL, NUMERIC

YesNo = Literal["Yes", "No"]
AddOn = Literal["Yes", "No", "No internet service"]
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer_id: Optional[str] = Field(default=None, max_length=20)
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120)
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: AddOn
    OnlineBackup: AddOn
    DeviceProtection: AddOn
    TechSupport: AddOn
    StreamingTV: AddOn
    StreamingMovies: AddOn
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"]
    MonthlyCharges: float = Field(ge=0, le=500)
    TotalCharges: Optional[float] = Field(default=None, ge=0, le=100000)



    @model_validator(mode="after")
    def services_must_agree(self):
        if (self.PhoneService == "No") != (self.MultipleLines == "No phone service"):
            raise ValueError("MultipleLines must be 'No phone service' exactly when PhoneService is 'No'")
        no_internet = [getattr(self, a) == "No internet service" for a in ADDONS]
        wants = [self.InternetService == "No"] * len(ADDONS)
        if no_internet != wants:
            raise ValueError("the six add-ons must all be 'No internet service' exactly when InternetService is 'No'")
        return self

    def features(self):
        return {c: getattr(self, c) for c in NUMERIC + CATEGORICAL}


def to_frame(customers):
    X = pd.DataFrame([c.features() for c in customers])
    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")
    return X


class Prediction(BaseModel):
    customer_id: Optional[str] = None
    churn_probability: float
    flagged: bool
    threshold: float
    model_version: str


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=100)


class BatchResponse(BaseModel):
    predictions: list[Prediction]

