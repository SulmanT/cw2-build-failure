# Model tests: check the trained model loads and gives sensible predictions
import json

import joblib
import pandas as pd

MODEL = "models/xgb.joblib"
METRICS = "models/xgb_metrics.json"


def test_model_predicts_probabilities():
    model = joblib.load(MODEL)
    df = pd.read_csv("data/cw1_clean_unscaled.csv", nrows=200)
    X = df.drop(columns=["failed", "timestamp_raw"])
    prob = model.predict_proba(X)[:, 1]
    assert len(prob) == 200
    assert ((prob >= 0) & (prob <= 1)).all()


def test_model_beats_minimum_quality():
    with open(METRICS) as f:
        m = json.load(f)
    # a random guess would give PR-AUC around 0.06 (the failure rate)
    assert m["pr_auc"] > 0.10
    assert m["recall"] > 0.20
