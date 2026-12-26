
import hashlib
import json
import platform
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn

from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

TRAIN_PATH = DATA_DIR / "train.csv"
METADATA_PATH = DATA_DIR / "metadata.json"

RANDOM_STATE = 42
CV_FOLDS = 5
EXPERIMENT_NAME = "Breast Cancer Classification"


def calculate_file_hash(file_path):
    """Calculate SHA-256 fingerprint of a file."""
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def load_training_data():
    """Load and prepare the training dataset."""
    train_df = pd.read_csv(TRAIN_PATH)

    if "target" not in train_df.columns:
        raise ValueError("Target column is missing.")

    X_train = train_df.drop(columns=["target"]).astype("float64")
    y_train = train_df["target"].astype("int64")

    if X_train.isnull().sum().sum() > 0:
        raise ValueError("Training features contain missing values.")

    return X_train, y_train


def get_models():
    """Define candidate machine learning models."""
    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                C=1.0,
                max_iter=2000,
                random_state=RANDOM_STATE
            ))
        ]),
        "random_forest": Pipeline([
            ("model", RandomForestClassifier(
                n_estimators=200,
                max_depth=None,
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ])
    }


def log_environment():
    """Log environment information to MLflow."""
    mlflow.log_params({
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "scikit_learn_version": sklearn.__version__,
        "mlflow_version": mlflow.__version__
    })


def train_and_compare():
    """Compare models using cross-validation and track results."""

    X_train, y_train = load_training_data()

    dataset_hash = calculate_file_hash(TRAIN_PATH)

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc"
    ]

    mlflow.set_experiment(EXPERIMENT_NAME)

    results = {}

    # Compare candidate models
    for model_name, model in get_models().items():

        with mlflow.start_run(run_name=model_name):

            scores = cross_validate(
                model,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                n_jobs=-1
            )

            mean_scores = {
                metric: float(scores[f"test_{metric}"].mean())
                for metric in scoring
            }

            std_scores = {
                metric: float(scores[f"test_{metric}"].std())
                for metric in scoring
            }

            mlflow.log_params({
                "model_name": model_name,
                "random_state": RANDOM_STATE,
                "cv_folds": CV_FOLDS,
                "selection_metric": "f1",
                "dataset_sha256": dataset_hash
            })

            log_environment()

            # Model-specific hyperparameters
            if model_name == "logistic_regression":
                mlflow.log_params({
                    "C": 1.0,
                    "max_iter": 2000
                })

            elif model_name == "random_forest":
                mlflow.log_params({
                    "n_estimators": 200,
                    "max_depth": "None"
                })

            mlflow.log_metrics({
                f"cv_mean_{metric}": value
                for metric, value in mean_scores.items()
            })

            mlflow.log_metrics({
                f"cv_std_{metric}": value
                for metric, value in std_scores.items()
            })

            results[model_name] = {
                "mean_scores": mean_scores,
                "std_scores": std_scores,
                "run_id": mlflow.active_run().info.run_id
            }

            print(f"\nModel: {model_name}")

            for metric, value in mean_scores.items():
                print(f"CV {metric}: {value:.4f}")

    # Select the model with the highest mean CV F1
    best_name = max(
        results,
        key=lambda name: results[name]["mean_scores"]["f1"]
    )

    best_model = get_models()[best_name]

    # Train selected model on the complete training dataset
    best_model.fit(X_train, y_train)

    # Save model comparison report
    report_path = PROJECT_ROOT / "model_comparison.json"

    report = {
        "experiment": EXPERIMENT_NAME,
        "dataset_sha256": dataset_hash,
        "selection_metric": "cv_mean_f1",
        "selected_model": best_name,
        "models": results
    }

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    # Create explicit MLflow input and output signature
    input_example = X_train.head(5)
    predictions = best_model.predict(input_example)

    signature = infer_signature(
        input_example,
        predictions.astype("int64")
    )

    # Log the selected model
    with mlflow.start_run(run_name="selected_model"):

        mlflow.log_params({
            "selected_model": best_name,
            "selection_metric": "cv_mean_f1",
            "random_state": RANDOM_STATE,
            "cv_folds": CV_FOLDS,
            "dataset_sha256": dataset_hash
        })

        log_environment()

        mlflow.log_metrics({
            f"cv_mean_{metric}": value
            for metric, value in results[best_name]["mean_scores"].items()
        })

        mlflow.log_metrics({
            f"cv_std_{metric}": value
            for metric, value in results[best_name]["std_scores"].items()
        })

        mlflow.sklearn.log_model(
            sk_model=best_model,
            name="selected-model",
            input_example=input_example,
            signature=signature
        )

        mlflow.log_artifact(str(METADATA_PATH))
        mlflow.log_artifact(str(report_path))

        selected_run_id = mlflow.active_run().info.run_id

    print("\nModel comparison completed.")
    print("Selected model:", best_name)
    print("Selected MLflow run:", selected_run_id)
    print("Comparison report:", report_path)


if __name__ == "__main__":
    train_and_compare()
