
import json
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient


PROJECT_ROOT = Path(__file__).resolve().parents[2]

COMPARISON_PATH = PROJECT_ROOT / "model_comparison.json"
EVALUATION_PATH = PROJECT_ROOT / "evaluation_results.json"

EXPERIMENT_NAME = "Breast Cancer Classification"
REGISTERED_MODEL_NAME = "breast-cancer-classifier"

MINIMUM_TEST_F1 = 0.95
MINIMUM_TEST_ROC_AUC = 0.95


def load_results():
    """Load model comparison and independent evaluation results."""

    if not COMPARISON_PATH.exists():
        raise FileNotFoundError("Model comparison report not found.")

    if not EVALUATION_PATH.exists():
        raise FileNotFoundError("Evaluation results not found.")

    with open(COMPARISON_PATH, "r", encoding="utf-8") as file:
        comparison = json.load(file)

    with open(EVALUATION_PATH, "r", encoding="utf-8") as file:
        evaluation = json.load(file)

    return comparison, evaluation


def validate_model(comparison, evaluation):
    """Check whether the selected model meets registration criteria."""

    selected_model = comparison["selected_model"]

    if evaluation["model"] != selected_model:
        raise ValueError(
            "Evaluation model does not match the selected model."
        )

    metrics = evaluation["metrics"]

    test_f1 = metrics["test_f1"]
    test_roc_auc = metrics["test_roc_auc"]

    print("\nRegistration eligibility")
    print("------------------------")
    print(f"Selected model: {selected_model}")
    print(f"Test F1: {test_f1:.4f}")
    print(f"Test ROC-AUC: {test_roc_auc:.4f}")

    if test_f1 < MINIMUM_TEST_F1:
        raise ValueError("Model failed the minimum test F1 requirement.")

    if test_roc_auc < MINIMUM_TEST_ROC_AUC:
        raise ValueError("Model failed the minimum test ROC-AUC requirement.")

    print("\nModel passed registration criteria.")


def register_model():
    """Register the evaluated model without creating duplicate versions."""

    comparison, evaluation = load_results()
    validate_model(comparison, evaluation)

    client = MlflowClient()

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

    if experiment is None:
        raise ValueError("MLflow experiment not found.")

    source_run_id = evaluation["source_run_id"]
    source_run = client.get_run(source_run_id)

    if source_run.info.status != "FINISHED":
        raise ValueError("Source training run is not finished.")

    # Find the selected logged model from the training run.
    logged_models = client.search_logged_models(
        experiment_ids=[experiment.experiment_id]
    )

    selected_logged_model = next(
        (
            item for item in logged_models
            if item.source_run_id == source_run_id
            and item.name == "selected-model"
            and getattr(item.status, "value", item.status) == "READY"
        ),
        None
    )

    if selected_logged_model is None:
        raise ValueError("Selected logged model was not found.")

    model_uri = selected_logged_model.model_uri

    # Create the registered model only if it does not exist.
    registered_models = client.search_registered_models()

    model_exists = any(
        item.name == REGISTERED_MODEL_NAME
        for item in registered_models
    )

    if not model_exists:
        client.create_registered_model(REGISTERED_MODEL_NAME)
        print("\nCreated registered model.")
    else:
        print("\nRegistered model already exists.")

    # Check whether this training run has already been registered.
    existing_versions = client.search_model_versions(
        filter_string=f"name='{REGISTERED_MODEL_NAME}'"
    )

    model_version = next(
        (
            item for item in existing_versions
            if item.run_id == source_run_id
        ),
        None
    )

    if model_version is not None:
        print("\nThis training run is already registered.")
        print("Reusing existing model version:", model_version.version)

    else:
        model_version = mlflow.register_model(
            model_uri=model_uri,
            name=REGISTERED_MODEL_NAME
        )
        print("\nCreated new model version:", model_version.version)

    # Set version metadata. Reapplying the same tags is safe.
    tags = {
        "source_run_id": source_run_id,
        "test_f1": str(evaluation["metrics"]["test_f1"]),
        "test_roc_auc": str(evaluation["metrics"]["test_roc_auc"]),
        "selection_metric": "cv_mean_f1",
    }

    for key, value in tags.items():
        client.set_model_version_tag(
            REGISTERED_MODEL_NAME,
            model_version.version,
            key,
            value
        )

    print("\nModel registration completed.")
    print("-----------------------------")
    print("Model name:", REGISTERED_MODEL_NAME)
    print("Model version:", model_version.version)
    print("Model status:", model_version.status)
    print("Source run:", source_run_id)
    print(
        "Model URI:",
        f"models:/{REGISTERED_MODEL_NAME}/{model_version.version}"
    )


if __name__ == "__main__":
    register_model()
