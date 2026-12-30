from typing import Literal, Optional
from fastapi import FastAPI
from pydantic import BaseModel, Field
import cvd

app = FastAPI(title="CVD risk (research use only)")
bundle = cvd.load_bundle()

class Patient(BaseModel):
    age: float = Field(ge=18, le=100)
    sex: Literal[0, 1]  # 0 female, 1 male
    ap_hi: float = Field(ge=70, le=250)
    ap_lo: float = Field(ge=40, le=150)
    height: Optional[float] = Field(None, ge=120, le=220)
    weight: Optional[float] = Field(None, ge=30, le=250)
    cholesterol: Optional[Literal[1, 2, 3]] = None
    gluc: Optional[Literal[1, 2, 3]] = None
    smoke: Optional[Literal[0, 1]] = None
    alco: Optional[Literal[0, 1]] = None
    active: Optional[Literal[0, 1]] = None

@app.post("/predict")
def predict(p: Patient):
    return cvd.predict(bundle, p.model_dump())
