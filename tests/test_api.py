"""Tests for the FastAPI prediction endpoint."""

import pytest
import json
import os

# Set a dummy model path to avoid loading during import
os.environ.setdefault("MODEL_PATH", "/tmp/dummy_model.joblib")

from fastapi.testclient import TestClient

from src.api import app, lifespan
from src.model import train_model, save_model
from src.data_generator import generate_real_estate_data
from src.config import MODEL_PATH


@pytest.fixture(scope="module")
def trained_model(tmp_path_factory):
    """Create and save a trained model for API tests."""
    df = generate_real_estate_data(n_samples=300, random_state=42)
    pipeline, results = train_model(df=df, model_type="gradient_boosting")
    model_dir = tmp_path_factory.mktemp("models")
    model_path = model_dir / "test_model.joblib"
    save_model(pipeline, results, model_path=model_path)
    return str(model_path)


@pytest.fixture
def client(trained_model):
    """Create a test client with a loaded model."""
    # We need to override the model loading in the app
    from src.api import _model
    import src.api as api_module
    
    api_module._model = None  # type: ignore[attr-defined]
    
    # Load the model manually
    from src.model import load_model
    api_module._model = load_model(trained_model)  # type: ignore[attr-defined]
    
    with TestClient(app) as test_client:
        yield test_client


class TestRootEndpoint:
    """Tests for the root endpoint."""

    def test_root_status(self, client):
        """Test root endpoint returns 200."""
        response = client.get("/")
        assert response.status_code == 200

    def test_root_content(self, client):
        """Test root endpoint returns expected keys."""
        response = client.get("/")
        data = response.json()
        assert "message" in data
        assert "version" in data
        assert "docs" in data
        assert "health" in data
        assert "predict" in data


class TestHealthEndpoint:
    """Tests for the health check endpoint."""

    def test_health_status(self, client):
        """Test health endpoint returns 200."""
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_response(self, client):
        """Test health endpoint structure."""
        response = client.get("/health")
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "version" in data
        assert data["model_loaded"] is True


class TestPredictEndpoint:
    """Tests for the prediction endpoint."""

    def test_predict_single_valid(self, client):
        """Test single prediction with valid data."""
        payload = {
            "property_type": "Single Family",
            "city_tier": 2,
            "square_footage": 2000,
            "bedrooms": 3,
            "bathrooms": 2.5,
            "lot_size": 5000,
            "year_built": 2005,
            "garage_spaces": 2,
            "distance_to_center": 10.0,
            "location_score": 7.5,
            "school_rating": 8.0,
            "hoa_fees": 0,
            "condition": 4,
            "crime_rate": 3.0,
            "days_on_market": 15,
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "predicted_price" in data
        assert data["predicted_price"] > 0
        assert data["currency"] == "USD"

    def test_predict_condo(self, client):
        """Test prediction for a condo."""
        payload = {
            "property_type": "Condo",
            "city_tier": 1,
            "square_footage": 900,
            "bedrooms": 1,
            "bathrooms": 1.0,
            "lot_size": 0,
            "year_built": 2015,
            "garage_spaces": 1,
            "distance_to_center": 2.0,
            "location_score": 9.0,
            "school_rating": 9.0,
            "hoa_fees": 400,
            "condition": 5,
            "crime_rate": 2.0,
            "days_on_market": 5,
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["predicted_price"] > 0

    def test_predict_invalid_property_type(self, client):
        """Test prediction with invalid property type."""
        payload = {
            "property_type": "Castle",
            "city_tier": 2,
            "square_footage": 5000,
            "bedrooms": 5,
            "bathrooms": 3.0,
            "lot_size": 10000,
            "year_built": 1990,
            "garage_spaces": 3,
            "distance_to_center": 15.0,
            "location_score": 5.0,
            "school_rating": 5.0,
            "hoa_fees": 0,
            "condition": 3,
            "crime_rate": 5.0,
            "days_on_market": 30,
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_predict_missing_field(self, client):
        """Test prediction with missing required field."""
        payload = {
            "property_type": "Single Family",
            "city_tier": 2,
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_predict_out_of_range(self, client):
        """Test prediction with out-of-range values."""
        payload = {
            "property_type": "Single Family",
            "city_tier": 10,  # Invalid: should be 1-4
            "square_footage": 2000,
            "bedrooms": 3,
            "bathrooms": 2.5,
            "lot_size": 5000,
            "year_built": 2005,
            "garage_spaces": 2,
            "distance_to_center": 10.0,
            "location_score": 7.5,
            "school_rating": 8.0,
            "hoa_fees": 0,
            "condition": 4,
            "crime_rate": 3.0,
            "days_on_market": 15,
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_predict_negative_square_footage(self, client):
        """Test prediction with negative square footage."""
        payload = {
            "property_type": "Single Family",
            "city_tier": 2,
            "square_footage": -100,
            "bedrooms": 3,
            "bathrooms": 2.5,
            "lot_size": 5000,
            "year_built": 2005,
            "garage_spaces": 2,
            "distance_to_center": 10.0,
            "location_score": 7.5,
            "school_rating": 8.0,
            "hoa_fees": 0,
            "condition": 4,
            "crime_rate": 3.0,
            "days_on_market": 15,
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 422


class TestBatchPredictEndpoint:
    """Tests for the batch prediction endpoint."""

    def test_batch_predict_valid(self, client):
        """Test batch prediction with valid data."""
        payload = {
            "properties": [
                {
                    "property_type": "Single Family",
                    "city_tier": 2,
                    "square_footage": 2000,
                    "bedrooms": 3,
                    "bathrooms": 2.5,
                    "lot_size": 5000,
                    "year_built": 2005,
                    "garage_spaces": 2,
                    "distance_to_center": 10.0,
                    "location_score": 7.5,
                    "school_rating": 8.0,
                    "hoa_fees": 0,
                    "condition": 4,
                    "crime_rate": 3.0,
                    "days_on_market": 15,
                },
                {
                    "property_type": "Condo",
                    "city_tier": 1,
                    "square_footage": 1000,
                    "bedrooms": 2,
                    "bathrooms": 1.0,
                    "lot_size": 0,
                    "year_built": 2018,
                    "garage_spaces": 1,
                    "distance_to_center": 3.0,
                    "location_score": 8.0,
                    "school_rating": 9.0,
                    "hoa_fees": 250,
                    "condition": 5,
                    "crime_rate": 2.0,
                    "days_on_market": 10,
                },
            ]
        }
        response = client.post("/predict/batch", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "predictions" in data
        assert data["count"] == 2
        assert len(data["predictions"]) == 2
        for pred in data["predictions"]:
            assert pred["predicted_price"] > 0

    def test_batch_predict_empty(self, client):
        """Test batch prediction with empty properties list."""
        payload = {"properties": []}
        response = client.post("/predict/batch", json=payload)
        assert response.status_code == 422

    def test_batch_predict_too_many(self, client):
        """Test batch prediction exceeds max limit."""
        properties = []
        base_property = {
            "property_type": "Single Family",
            "city_tier": 2,
            "square_footage": 2000,
            "bedrooms": 3,
            "bathrooms": 2.5,
            "lot_size": 5000,
            "year_built": 2005,
            "garage_spaces": 2,
            "distance_to_center": 10.0,
            "location_score": 7.5,
            "school_rating": 8.0,
            "hoa_fees": 0,
            "condition": 4,
            "crime_rate": 3.0,
            "days_on_market": 15,
        }
        for i in range(101):
            prop = base_property.copy()
            prop["square_footage"] = 1000 + i * 10
            properties.append(prop)
        payload = {"properties": properties}
        response = client.post("/predict/batch", json=payload)
        assert response.status_code == 422

    def test_batch_predict_different_types(self, client):
        """Test batch prediction with all property types."""
        property_types = ["Single Family", "Condo", "Townhouse", "Multi-Family"]
        properties = []
        base = {
            "city_tier": 2,
            "square_footage": 1500,
            "bedrooms": 3,
            "bathrooms": 2.0,
            "lot_size": 3000,
            "year_built": 2000,
            "garage_spaces": 1,
            "distance_to_center": 8.0,
            "location_score": 6.0,
            "school_rating": 7.0,
            "hoa_fees": 100,
            "condition": 3,
            "crime_rate": 4.0,
            "days_on_market": 20,
        }
        for pt in property_types:
            prop = base.copy()
            prop["property_type"] = pt
            properties.append(prop)
        
        payload = {"properties": properties}
        response = client.post("/predict/batch", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["count"] == 4


class TestErrorHandling:
    """Tests for error handling."""

    def test_invalid_endpoint(self, client):
        """Test request to invalid endpoint."""
        response = client.get("/nonexistent")
        assert response.status_code == 404

    def test_malformed_json(self, client):
        """Test request with malformed JSON."""
        response = client.post(
            "/predict",
            data="not valid json",
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 422

    def test_wrong_method(self, client):
        """Test using wrong HTTP method."""
        response = client.get("/predict")
        assert response.status_code == 405
