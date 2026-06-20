# train.py
# ---------------------------------------------------------
# Loads train/test data from the Hugging Face Dataset space,
# builds a preprocessing + classification pipeline, tunes
# hyperparameters with GridSearchCV, logs every run to MLflow,
# evaluates the best model, and registers/uploads the best
# model artifact to the Hugging Face Model Hub.
# ---------------------------------------------------------

import os
import json
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
from xgboost import XGBClassifier
from huggingface_hub import HfApi, hf_hub_download, create_repo

HF_USERNAME = os.getenv("HF_USERNAME", "arya-singh-17")
DATASET_REPO_ID = f"{HF_USERNAME}/tourism-wellness-package-dataset"
MODEL_REPO_ID = f"{HF_USERNAME}/tourism-wellness-package-model"
HF_TOKEN = os.getenv("HF_TOKEN")

TARGET = "ProdTaken"
NUMERIC_FEATURES = [
    "Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting",
    "NumberOfFollowups", "PreferredPropertyStar", "NumberOfTrips",
    "Passport", "PitchSatisfactionScore", "OwnCar",
    "NumberOfChildrenVisiting", "MonthlyIncome",
]
CATEGORICAL_FEATURES = [
    "TypeofContact", "Occupation", "Gender", "ProductPitched",
    "MaritalStatus", "Designation",
]


def load_train_test():
    train_path = hf_hub_download(repo_id=DATASET_REPO_ID, filename="train.csv", repo_type="dataset", token=HF_TOKEN)
    test_path = hf_hub_download(repo_id=DATASET_REPO_ID, filename="test.csv", repo_type="dataset", token=HF_TOKEN)
    return pd.read_csv(train_path), pd.read_csv(test_path)


def build_preprocessor():
    return ColumnTransformer(transformers=[
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])


MODEL_GRID = {
    "RandomForest": (
        RandomForestClassifier(random_state=42, class_weight="balanced"),
        {"model__n_estimators": [200, 400], "model__max_depth": [6, 10, None], "model__min_samples_leaf": [1, 3]},
    ),
    "GradientBoosting": (
        GradientBoostingClassifier(random_state=42),
        {"model__n_estimators": [150, 300], "model__learning_rate": [0.05, 0.1], "model__max_depth": [2, 3]},
    ),
    "XGBoost": (
        XGBClassifier(random_state=42, eval_metric="logloss"),
        {"model__n_estimators": [200, 400], "model__max_depth": [3, 5], "model__learning_rate": [0.05, 0.1]},
    ),
}


def evaluate(model, X_test, y_test):
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        "roc_auc": roc_auc_score(y_test, proba),
    }


def main():
    mlflow.set_experiment("tourism-wellness-package-prediction")

    train_df, test_df = load_train_test()
    X_train, y_train = train_df.drop(columns=[TARGET]), train_df[TARGET]
    X_test, y_test = test_df.drop(columns=[TARGET]), test_df[TARGET]

    best_score, best_run_info, best_pipeline = -1, None, None

    for name, (estimator, param_grid) in MODEL_GRID.items():
        with mlflow.start_run(run_name=name):
            preprocessor = build_preprocessor()
            pipe = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
            search = GridSearchCV(pipe, param_grid, scoring="f1", cv=5, n_jobs=-1)
            search.fit(X_train, y_train)

            mlflow.log_params(search.best_params_)
            mlflow.log_param("model_type", name)

            metrics = evaluate(search.best_estimator_, X_test, y_test)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(search.best_estimator_, artifact_path="model", serialization_format="cloudpickle")

            print(f"{name}: best_params={search.best_params_} metrics={metrics}")

            if metrics["f1"] > best_score:
                best_score = metrics["f1"]
                best_run_info = {"model_type": name, **metrics, **search.best_params_}
                best_pipeline = search.best_estimator_

    os.makedirs("tourism_project/model_building", exist_ok=True)
    model_path = "tourism_project/model_building/best_model.joblib"
    joblib.dump(best_pipeline, model_path)
    with open("tourism_project/model_building/best_model_metrics.json", "w") as f:
        json.dump(best_run_info, f, indent=2)

    print("Best model:", best_run_info)

    create_repo(repo_id=MODEL_REPO_ID, repo_type="model", token=HF_TOKEN, exist_ok=True, private=False)
    api = HfApi(token=HF_TOKEN)
    api.upload_file(path_or_fileobj=model_path, path_in_repo="best_model.joblib",
                     repo_id=MODEL_REPO_ID, repo_type="model")
    print(f"Model registered at: https://huggingface.co/{MODEL_REPO_ID}")


if __name__ == "__main__":
    main()
