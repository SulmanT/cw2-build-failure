# Monitoring: compare "new" data (Mar-Apr 2026) with the training data
# 1) data drift with Evidently   2) model performance on the new data
import json
import os

import joblib
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from train import TRAIN_END, TEST_END, evaluate, split_xy

DRIFT_LIMIT = 0.30      # retrain if more than 30% of features drift
PR_AUC_LIMIT = 0.18     # retrain if PR-AUC on new data falls below this


def main():
    df = pd.read_csv("data/cw1_clean_unscaled.csv", parse_dates=["timestamp_raw"])
    reference = df[df["timestamp_raw"] < TRAIN_END]          # what the model learned from
    current = df[df["timestamp_raw"] >= TEST_END]            # "new" production data

    features = [c for c in df.columns if c not in ["failed", "timestamp_raw"]]

    # 1) Data drift report (saved as HTML for the demo)
    report = Report([DataDriftPreset()])
    result = report.run(reference_data=reference[features], current_data=current[features])
    os.makedirs("reports", exist_ok=True)
    result.save_html("reports/drift_report.html")

    drift = result.dict()["metrics"][0]["value"]            # drifted column count + share
    drift_share = round(float(drift["share"]), 3)

    # 2) Model performance on the new data
    model = joblib.load("models/xgb.joblib")
    X_new, y_new = split_xy(current)
    new_metrics = evaluate(model, X_new, y_new)

    retrain = drift_share > DRIFT_LIMIT or new_metrics["pr_auc"] < PR_AUC_LIMIT
    summary = {"drift_share": drift_share, "new_data_metrics": new_metrics, "retrain_needed": bool(retrain)}
    with open("reports/monitoring.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
