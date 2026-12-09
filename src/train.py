# Train a model to predict CI/CD build failures and track it with MLflow
import argparse
import json
import os

import joblib
import mlflow
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

TRAIN_END = "2026-02-01"   # train on Jan 2025 - Jan 2026
TEST_END = "2026-03-01"    # test on Feb 2026 (Mar-Apr 2026 is kept as "new" data)


def load_data(path):
    df = pd.read_csv(path, parse_dates=["timestamp_raw"])
    train = df[df["timestamp_raw"] < TRAIN_END]
    test = df[(df["timestamp_raw"] >= TRAIN_END) & (df["timestamp_raw"] < TEST_END)]
    return train, test


def split_xy(df):
    X = df.drop(columns=["failed", "timestamp_raw"])
    y = df["failed"]
    return X, y


def build_model(name, y_train):
    if name == "lr":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=2000, class_weight="balanced"))
    ratio = (y_train == 0).sum() / (y_train == 1).sum()   # handle the 5.7% imbalance
    return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                         scale_pos_weight=ratio, eval_metric="aucpr")


def evaluate(model, X, y):
    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= 0.5).astype(int)
    return {
        "precision": round(precision_score(y, pred), 4),
        "recall": round(recall_score(y, pred), 4),
        "f1": round(f1_score(y, pred), 4),
        "pr_auc": round(average_precision_score(y, prob), 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["lr", "xgb"], default="xgb")
    parser.add_argument("--data", default="data/cw1_clean_unscaled.csv")
    args = parser.parse_args()

    train, test = load_data(args.data)
    X_train, y_train = split_xy(train)
    X_test, y_test = split_xy(test)

    mlflow.set_experiment("build-failure-prediction")
    with mlflow.start_run(run_name=args.model):
        model = build_model(args.model, y_train)
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_test, y_test)

        mlflow.log_param("model", args.model)
        mlflow.log_param("train_rows", len(train))
        mlflow.log_param("test_rows", len(test))
        mlflow.log_metrics(metrics)

        os.makedirs("models", exist_ok=True)
        joblib.dump(model, f"models/{args.model}.joblib")
        mlflow.log_artifact(f"models/{args.model}.joblib")
        with open(f"models/{args.model}_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

    print(args.model, metrics)


if __name__ == "__main__":
    main()
