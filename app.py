# app.py
# Task 4: a FastAPI app with two routes
#   POST /predict_price  -> best regression model from Task 2 (SVR), returns the price in SAR
#   POST /predict_class  -> best classification model from Task 3 (MLP), returns Gear_Type or Options
# Run it with:  uvicorn app:app --host 0.0.0.0 --port 8000
# Test page:    http://localhost:8000/docs

import logging
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from preprocess import prepare

# print the logs to the terminal, so we can see them with "docker logs"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("cars-api")

app = FastAPI(title="Saudi Used Cars API",
              description="AI305 project - Task 4: price prediction and classification")

# load the saved models once, when the app starts
regression = joblib.load("models/best_regression_model.joblib")
classifiers = {
    "Gear_Type": joblib.load("models/best_gear_type_model.joblib"),
    "Options": joblib.load("models/best_options_model.joblib"),
}
log.info("Models loaded: regression + classifiers for %s", list(classifiers))


# what a car looks like. FastAPI checks every request against this class automatically
class Car(BaseModel):
    Make: str
    Type: str
    Year: int
    Engine_Size: Optional[float] = None     # can be empty, it is filled like in training
    Mileage: Optional[float] = None         # can be empty, it is filled like in training
    Origin: str
    Options: Optional[str] = None           # not needed when Options is the target
    Fuel_Type: str
    Gear_Type: Optional[str] = None         # not needed when Gear_Type is the target
    Color: str
    Region: str

    # example shown on the /docs page
    model_config = {"json_schema_extra": {"examples": [{
        "Make": "Toyota", "Type": "Camry", "Year": 2018, "Engine_Size": 2.5, "Mileage": 80000,
        "Origin": "Saudi", "Options": "Full", "Fuel_Type": "Gas", "Gear_Type": "Automatic",
        "Color": "White", "Region": "Riyadh"}]}}


def to_dataframe(car: Car):
    """One car -> a one-row table (Engine_Size / Mileage as numbers, None becomes NaN)."""
    df = pd.DataFrame([car.model_dump()])
    df[["Engine_Size", "Mileage"]] = df[["Engine_Size", "Mileage"]].astype(float)
    return df


@app.get("/")
def home():
    return {"status": "ok",
            "routes": {"POST /predict_price": "best regression model (Task 2)",
                       "POST /predict_class?target=Gear_Type|Options": "best classification model (Task 3)"},
            "test page": "/docs"}


@app.post("/predict_price")
def predict_price(car: Car):
    # Options and Gear_Type are inputs of the price model, so here they are required
    if car.Options is None or car.Gear_Type is None:
        raise HTTPException(status_code=400, detail="Options and Gear_Type are needed to predict the price")
    df = to_dataframe(car)
    X = prepare(df, regression)
    price = float(np.exp(regression["model"].predict(X))[0])        # the model predicts log(Price)
    result = {"Make": car.Make, "Type": car.Type, "Year": car.Year,
              "predicted_price_SAR": round(price, -2)}
    log.info("/predict_price -> %s", result)
    return result


@app.post("/predict_class")
def predict_class(car: Car, target: Literal["Gear_Type", "Options"] = "Gear_Type"):
    saved = classifiers[target]
    # the other categorical column is an input, so it must be there
    other = "Options" if target == "Gear_Type" else "Gear_Type"
    if getattr(car, other) is None:
        raise HTTPException(status_code=400, detail=f"{other} is needed to predict {target}")
    df = to_dataframe(car)
    X = prepare(df, saved)
    label = str(saved["model"].predict(X)[0])
    confidence = float(saved["model"].predict_proba(X).max())
    result = {"Make": car.Make, "Type": car.Type, "Year": car.Year, "target": target,
              "predicted_class": label, "confidence": round(confidence, 2)}
    log.info("/predict_class -> %s", result)
    return result
