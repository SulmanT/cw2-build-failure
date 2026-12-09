# Retraining: train again with newer data, and keep the new model only if it is better
import json

import joblib
import mlflow
import pandas as pd

from train import build_model, evaluate, split_xy

RETRAIN_END = "2026-04-01"   # now train on everything up to end of March 2026
HOLDOUT_START = "2026-04-01" # April 2026 is used to compare old vs new model


def main():
    df = pd.read_csv("data/cw1_clean_unscaled.csv", parse_dates=["timestamp_raw"])
    train = df[df["timestamp_raw"] < RETRAIN_END]
    holdout = df[df["timestamp_raw"] >= HOLDOUT_START]
    X_train, y_train = split_xy(train)
    X_hold, y_hold = split_xy(holdout)

    old_model = joblib.load("models/xgb.joblib")
    old_metrics = evaluate(old_model, X_hold, y_hold)

    mlflow.set_experiment("build-failure-prediction")
    with mlflow.start_run(run_name="xgb_retrained"):
        new_model = build_model("xgb", y_train)
        new_model.fit(X_train, y_train)
        new_metrics = evaluate(new_model, X_hold, y_hold)
        mlflow.log_param("model", "xgb")
        mlflow.log_param("train_rows", len(train))
        mlflow.log_param("test_rows", len(holdout))
        mlflow.log_metrics(new_metrics)

    print("Old model on April 2026:", old_metrics)
    print("Retrained model on April 2026:", new_metrics)

    if new_metrics["pr_auc"] >= old_metrics["pr_auc"]:
        joblib.dump(new_model, "models/xgb.joblib")
        with open("models/xgb_metrics.json", "w") as f:
            json.dump(new_metrics, f, indent=2)
        print("Retrained model is better -> it replaces the old model")
    else:
        print("Retrained model is not better -> keep the old model")


if __name__ == "__main__":
    main()
