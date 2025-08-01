import pytest  # Pytest for testing
from fastapi.testclient import TestClient  # FastAPI test client
from unittest.mock import patch, MagicMock  # For mocking
import sys  # System functions
import os  # OS functions

# Ensure src is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))  # Add src to sys.path
from api import app  # Import FastAPI app

client = TestClient(app)  # Create test client

# Sample input for Titanic prediction
sample_input = {
    "Age": 25,
    "Fare": 50,
    "Sex": "male",
    "SibSp": 0,
    "Parch": 0,
    "Pclass": 3,
    "Embarked": "S"
}

@pytest.fixture(autouse=True)
def patch_mlflow(monkeypatch):
    # Patch model predict to always return [1]
    mock_model = MagicMock()
    mock_model.predict.return_value = [1]
    monkeypatch.setattr("api.model_a", mock_model)
    monkeypatch.setattr("api.model_b", mock_model)
    monkeypatch.setattr("api.model_a_version", "test_a")
    monkeypatch.setattr("api.model_b_version", "test_b")
    yield

def test_health():
    # Test the /health endpoint
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "healthy"

def test_model_info():
    # Test the /model_info endpoint
    resp = client.get("/model_info")
    assert resp.status_code == 200
    assert "model_a" in resp.json()
    assert "model_b" in resp.json()

def test_predict_survival():
    # Test the /predict_survival endpoint
    resp = client.post("/predict_survival", json=sample_input)
    assert resp.status_code == 200
    data = resp.json()
    assert "request_id" in data
    assert "model_version" in data
    assert "prediction" in data
    assert data["prediction"] in [0, 1]

def test_predict_survival_batch():
    # Test the /predict_survival_batch endpoint
    batch = [sample_input, sample_input]
    resp = client.post("/predict_survival_batch", json=batch)
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list)
    assert len(data) == 2
    for item in data:
        assert "user_prediction" in item
        assert "model_a_prediction" in item
        assert "model_b_prediction" in item

def test_predict_with_all_models():
    # Test the /predict_with_all_models endpoint
    resp = client.post("/predict_with_all_models", json=sample_input)
    assert resp.status_code == 200
    data = resp.json()
    assert "model_a" in data
    assert "model_b" in data
    assert "prediction" in data["model_a"]
    assert "prediction" in data["model_b"]

def test_predict_survival_by_version():
    # Test the /predict_survival_by_version endpoint
    payload = dict(sample_input)
    payload["model_name"] = "TitanicEnsembleModel"
    payload["version_or_alias"] = "staging"
    with patch("mlflow.sklearn.load_model") as mock_load_model:
        mock_model = MagicMock()
        mock_model.predict.return_value = [1]
        mock_load_model.return_value = mock_model
        resp = client.post("/predict_survival_by_version", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["model_name"] == "TitanicEnsembleModel"
        assert data["version_or_alias"] == "staging"
        assert data["prediction"] in [0, 1]

def test_predict_survival_missing_model(monkeypatch):
    # Test /predict_survival when models are missing
    monkeypatch.setattr("api.model_a", None)
    monkeypatch.setattr("api.model_b", None)
    resp = client.post("/predict_survival", json=sample_input)
    assert resp.status_code == 503
    assert "Model(s) not loaded" in resp.json()["detail"] 