
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field


MODEL_NAME = "breast-cancer-classifier"
MODEL_ALIAS = "champion"

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "model"
    / "model.pkl"
)

FEATURE_NAMES = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean compactness",
    "mean concavity",
    "mean concave points",
    "mean symmetry",
    "mean fractal dimension",
    "radius error",
    "texture error",
    "perimeter error",
    "area error",
    "smoothness error",
    "compactness error",
    "concavity error",
    "concave points error",
    "symmetry error",
    "fractal dimension error",
    "worst radius",
    "worst texture",
    "worst perimeter",
    "worst area",
    "worst smoothness",
    "worst compactness",
    "worst concavity",
    "worst concave points",
    "worst symmetry",
    "worst fractal dimension",
]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mean_radius: float = Field(alias="mean radius", gt=0)
    mean_texture: float = Field(alias="mean texture", gt=0)
    mean_perimeter: float = Field(alias="mean perimeter", gt=0)
    mean_area: float = Field(alias="mean area", gt=0)
    mean_smoothness: float = Field(alias="mean smoothness", gt=0)
    mean_compactness: float = Field(alias="mean compactness", gt=0)
    mean_concavity: float = Field(alias="mean concavity", ge=0)
    mean_concave_points: float = Field(alias="mean concave points", ge=0)
    mean_symmetry: float = Field(alias="mean symmetry", gt=0)
    mean_fractal_dimension: float = Field(alias="mean fractal dimension", gt=0)

    radius_error: float = Field(alias="radius error", gt=0)
    texture_error: float = Field(alias="texture error", gt=0)
    perimeter_error: float = Field(alias="perimeter error", gt=0)
    area_error: float = Field(alias="area error", gt=0)
    smoothness_error: float = Field(alias="smoothness error", gt=0)
    compactness_error: float = Field(alias="compactness error", gt=0)
    concavity_error: float = Field(alias="concavity error", ge=0)
    concave_points_error: float = Field(alias="concave points error", ge=0)
    symmetry_error: float = Field(alias="symmetry error", gt=0)
    fractal_dimension_error: float = Field(alias="fractal dimension error", gt=0)

    worst_radius: float = Field(alias="worst radius", gt=0)
    worst_texture: float = Field(alias="worst texture", gt=0)
    worst_perimeter: float = Field(alias="worst perimeter", gt=0)
    worst_area: float = Field(alias="worst area", gt=0)
    worst_smoothness: float = Field(alias="worst smoothness", gt=0)
    worst_compactness: float = Field(alias="worst compactness", gt=0)
    worst_concavity: float = Field(alias="worst concavity", ge=0)
    worst_concave_points: float = Field(alias="worst concave points", ge=0)
    worst_symmetry: float = Field(alias="worst symmetry", gt=0)
    worst_fractal_dimension: float = Field(alias="worst fractal dimension", gt=0)


model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    model = joblib.load(MODEL_PATH)

    yield

    model = None


app = FastAPI(
    title="Breast Cancer Classification API",
    description="API serving a registered and exported MLflow model.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": MODEL_NAME,
        "model_alias": MODEL_ALIAS,
    }


@app.post("/predict")
def predict(request: PredictionRequest):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded.",
        )

    try:
        input_data = request.model_dump(by_alias=True)

        input_df = pd.DataFrame(
            [[input_data[name] for name in FEATURE_NAMES]],
            columns=FEATURE_NAMES,
        )

        prediction = int(model.predict(input_df)[0])
        probabilities = model.predict_proba(input_df)[0]

        return {
            "prediction": prediction,
            "prediction_label": (
                "malignant" if prediction == 0 else "benign"
            ),
            "probabilities": {
                "malignant": float(probabilities[0]),
                "benign": float(probabilities[1]),
            },
            "model": MODEL_NAME,
            "model_alias": MODEL_ALIAS,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}",
        ) from error
