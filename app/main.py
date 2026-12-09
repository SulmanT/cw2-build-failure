# Prediction API: send the details of a build, get the chance that it fails
import joblib
import pandas as pd
from fastapi import FastAPI

app = FastAPI(title="CI/CD Build Failure Predictor")
model = joblib.load("models/xgb.joblib")
FEATURES = list(model.feature_names_in_)


@app.get("/")
def health():
    return {"status": "ok", "model": "xgboost", "features": len(FEATURES)}


@app.post("/predict")
def predict(build: dict):
    # any feature that is not sent is set to 0
    row = pd.DataFrame([{f: build.get(f, 0) for f in FEATURES}])
    prob = float(model.predict_proba(row)[0, 1])
    return {"failure_probability": round(prob, 3),
            "prediction": "likely to FAIL" if prob >= 0.5 else "likely to PASS"}
