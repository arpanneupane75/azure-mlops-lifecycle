
import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow.tracking import MlflowClient

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
TEST_PATH = DATA_DIR / "test.csv"

EXPERIMENT_NAME = "Breast Cancer Classification"


def load_selected_model():
    """Load the latest selected model from MLflow."""

    client = MlflowClient()

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

    if experiment is None:
        raise ValueError("MLflow experiment not found.")

    # Find the latest completed selected-model training run
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="tags.mlflow.runName = 'selected_model'",
        order_by=["attributes.start_time DESC"],
        max_results=1
    )

    if not runs:
        raise ValueError("No selected-model training run found.")

    selected_run = runs[0]

    if selected_run.info.status != "FINISHED":
        raise ValueError("Selected-model training run did not finish.")

    # Find the logged model associated with that exact run
    logged_models = client.search_logged_models(
        experiment_ids=[experiment.experiment_id]
    )

    model_record = next(
        (
            item for item in logged_models
            if item.source_run_id == selected_run.info.run_id
            and item.name == "selected-model"
            and getattr(item.status, "value", item.status) == "READY"
        ),
        None
    )

    if model_record is None:
        raise ValueError(
            "Selected model artifact not found or model is not READY."
        )

    # Load using the Logged Model URI
    model = mlflow.sklearn.load_model(model_record.model_uri)

    selected_model = selected_run.data.params["selected_model"]

    print("Loaded model:", selected_model)
    print("Model ID:", model_record.model_id)
    print("Training run ID:", selected_run.info.run_id)

    return model, selected_model, selected_run.info.run_id


def load_test_data():
    """Load the independent test dataset."""

    if not TEST_PATH.exists():
        raise FileNotFoundError(f"Test dataset not found: {TEST_PATH}")

    test_df = pd.read_csv(TEST_PATH)

    if "target" not in test_df.columns:
        raise ValueError("Target column is missing from test dataset.")

    X_test = test_df.drop(columns=["target"]).astype("float64")
    y_test = test_df["target"].astype("int64")

    if X_test.isnull().sum().sum() > 0:
        raise ValueError("Test features contain missing values.")

    return X_test, y_test


def evaluate_model():
    """Evaluate the selected model on the untouched test dataset."""

    model, model_name, source_run_id = load_selected_model()

    X_test, y_test = load_test_data()

    # Generate predictions
    y_pred = model.predict(X_test)

    if not hasattr(model, "predict_proba"):
        raise ValueError("Selected model does not support predict_proba.")

    y_prob = model.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    metrics = {
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "test_precision": float(
            precision_score(y_test, y_pred, zero_division=0)
        ),
        "test_recall": float(
            recall_score(y_test, y_pred, zero_division=0)
        ),
        "test_f1": float(
            f1_score(y_test, y_pred, zero_division=0)
        ),
        "test_roc_auc": float(
            roc_auc_score(y_test, y_prob)
        )
    }

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    # Classification report
    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    # Prepare evaluation results
    results = {
        "model": model_name,
        "source_run_id": source_run_id,
        "test_samples": len(y_test),
        "metrics": metrics,
        "confusion_matrix": cm.tolist(),
        "classification_report": report
    }

    # Save evaluation results locally
    results_path = PROJECT_ROOT / "evaluation_results.json"

    with open(results_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    # Log evaluation in a separate MLflow run
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="final_test_evaluation"):

        mlflow.log_params({
            "selected_model": model_name,
            "source_training_run_id": source_run_id,
            "evaluation_dataset": "independent_test_set",
            "test_samples": len(y_test)
        })

        mlflow.log_metrics(metrics)

        mlflow.log_artifact(str(results_path))

        evaluation_run_id = mlflow.active_run().info.run_id

    # Display results
    print("\nFinal Test Evaluation")
    print("---------------------")
    print("Selected model:", model_name)
    print("Test samples:", len(y_test))

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        zero_division=0
    ))

    print("\nEvaluation completed successfully.")
    print("Evaluation MLflow run:", evaluation_run_id)
    print("Results saved:", results_path)


if __name__ == "__main__":
    evaluate_model()
