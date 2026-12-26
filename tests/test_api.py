
from fastapi.testclient import TestClient

from src.api import app


TEST_FEATURES = [
    17.99, 10.38, 122.8, 1001.0, 0.1184,
    0.2776, 0.3001, 0.1471, 0.2419, 0.07871,
    1.095, 0.9053, 8.589, 153.4, 0.006399,
    0.04904, 0.05373, 0.01587, 0.03003, 0.006193,
    25.38, 17.33, 184.6, 2019.0, 0.1622,
    0.6656, 0.7119, 0.2654, 0.4601, 0.1189,
]


TEST_INPUT = {
    "mean radius": 17.99,
    "mean texture": 10.38,
    "mean perimeter": 122.8,
    "mean area": 1001.0,
    "mean smoothness": 0.1184,
    "mean compactness": 0.2776,
    "mean concavity": 0.3001,
    "mean concave points": 0.1471,
    "mean symmetry": 0.2419,
    "mean fractal dimension": 0.07871,
    "radius error": 1.095,
    "texture error": 0.9053,
    "perimeter error": 8.589,
    "area error": 153.4,
    "smoothness error": 0.006399,
    "compactness error": 0.04904,
    "concavity error": 0.05373,
    "concave points error": 0.01587,
    "symmetry error": 0.03003,
    "fractal dimension error": 0.006193,
    "worst radius": 25.38,
    "worst texture": 17.33,
    "worst perimeter": 184.6,
    "worst area": 2019.0,
    "worst smoothness": 0.1622,
    "worst compactness": 0.6656,
    "worst concavity": 0.7119,
    "worst concave points": 0.2654,
    "worst symmetry": 0.4601,
    "worst fractal dimension": 0.1189,
}


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_alias"] == "champion"


def test_prediction_endpoint():
    with TestClient(app) as client:
        response = client.post("/predict", json=TEST_INPUT)

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in [0, 1]
    assert result["prediction_label"] in ["malignant", "benign"]

    probabilities = result["probabilities"]

    assert 0 <= probabilities["malignant"] <= 1
    assert 0 <= probabilities["benign"] <= 1

    assert abs(
        probabilities["malignant"] + probabilities["benign"] - 1
    ) < 1e-6


def test_array_prediction_endpoint():
    with TestClient(app) as client:
        response = client.post(
            "/predict/array",
            json={"features": TEST_FEATURES},
        )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == 0
    assert result["prediction_label"] == "malignant"


def test_array_prediction_invalid_length():
    with TestClient(app) as client:
        response = client.post(
            "/predict/array",
            json={"features": TEST_FEATURES[:29]},
        )

    assert response.status_code == 422


def test_array_prediction_too_many_features():
    with TestClient(app) as client:
        response = client.post(
            "/predict/array",
            json={"features": TEST_FEATURES + [1.0]},
        )

    assert response.status_code == 422


def test_array_prediction_negative_value():
    invalid_features = TEST_FEATURES.copy()
    invalid_features[0] = -1.0

    with TestClient(app) as client:
        response = client.post(
            "/predict/array",
            json={"features": invalid_features},
        )

    assert response.status_code == 422


def test_invalid_prediction_input():
    with TestClient(app) as client:
        response = client.post("/predict", json={})

    assert response.status_code == 422
