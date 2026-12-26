
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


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


PositiveValue = Annotated[float, Field(gt=0)]
NonNegativeValue = Annotated[float, Field(ge=0)]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mean_radius: PositiveValue = Field(alias="mean radius")
    mean_texture: PositiveValue = Field(alias="mean texture")
    mean_perimeter: PositiveValue = Field(alias="mean perimeter")
    mean_area: PositiveValue = Field(alias="mean area")
    mean_smoothness: PositiveValue = Field(alias="mean smoothness")
    mean_compactness: PositiveValue = Field(alias="mean compactness")
    mean_concavity: NonNegativeValue = Field(alias="mean concavity")
    mean_concave_points: NonNegativeValue = Field(alias="mean concave points")
    mean_symmetry: PositiveValue = Field(alias="mean symmetry")
    mean_fractal_dimension: PositiveValue = Field(alias="mean fractal dimension")

    radius_error: PositiveValue = Field(alias="radius error")
    texture_error: PositiveValue = Field(alias="texture error")
    perimeter_error: PositiveValue = Field(alias="perimeter error")
    area_error: PositiveValue = Field(alias="area error")
    smoothness_error: PositiveValue = Field(alias="smoothness error")
    compactness_error: PositiveValue = Field(alias="compactness error")
    concavity_error: NonNegativeValue = Field(alias="concavity error")
    concave_points_error: NonNegativeValue = Field(alias="concave points error")
    symmetry_error: PositiveValue = Field(alias="symmetry error")
    fractal_dimension_error: PositiveValue = Field(alias="fractal dimension error")

    worst_radius: PositiveValue = Field(alias="worst radius")
    worst_texture: PositiveValue = Field(alias="worst texture")
    worst_perimeter: PositiveValue = Field(alias="worst perimeter")
    worst_area: PositiveValue = Field(alias="worst area")
    worst_smoothness: PositiveValue = Field(alias="worst smoothness")
    worst_compactness: PositiveValue = Field(alias="worst compactness")
    worst_concavity: NonNegativeValue = Field(alias="worst concavity")
    worst_concave_points: NonNegativeValue = Field(alias="worst concave points")
    worst_symmetry: PositiveValue = Field(alias="worst symmetry")
    worst_fractal_dimension: PositiveValue = Field(alias="worst fractal dimension")


class PredictionArrayRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: list[float] = Field(min_length=30, max_length=30)

    @model_validator(mode="after")
    def validate_features(self):
        for index, value in enumerate(self.features):
            if value < 0:
                raise ValueError(
                    f"Feature at position {index} cannot be negative."
                )
        return self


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
    version="1.1.0",
    lifespan=lifespan,
)


def make_prediction(features):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded.",
        )

    try:
        input_df = pd.DataFrame(
            [features],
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


@app.get("/health")
def health():
    return {
        "status": "healthy" if model is not None else "unavailable",
        "model": MODEL_NAME,
        "model_alias": MODEL_ALIAS,
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    input_data = request.model_dump(by_alias=True)

    features = [
        input_data[name]
        for name in FEATURE_NAMES
    ]

    return make_prediction(features)


@app.post("/predict/array")
def predict_array(request: PredictionArrayRequest):
    return make_prediction(request.features)
