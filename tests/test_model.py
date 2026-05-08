"""Tests for the model training pipeline module."""

from pathlib import Path

import pytest
import numpy as np
import pandas as pd
import joblib

from src.model import (
    build_model_pipeline,
    calculate_metrics,
    train_model,
    extract_feature_importance,
    save_model,
    load_model,
    predict,
)
from src.data_generator import generate_real_estate_data


class TestBuildModelPipeline:
    """Tests for build_model_pipeline."""

    def test_gradient_boosting_pipeline(self):
        """Test building a Gradient Boosting pipeline."""
        pipeline = build_model_pipeline(model_type="gradient_boosting")
        assert "preprocessor" in pipeline.named_steps
        assert "model" in pipeline.named_steps

    def test_random_forest_pipeline(self):
        """Test building a Random Forest pipeline."""
        pipeline = build_model_pipeline(model_type="random_forest")
        assert "preprocessor" in pipeline.named_steps
        assert "model" in pipeline.named_steps

    def test_invalid_model_type(self):
        """Test that invalid model type raises ValueError."""
        with pytest.raises(ValueError):
            build_model_pipeline(model_type="invalid_model")

    def test_custom_params(self):
        """Test pipeline with custom hyperparameters."""
        params = {"n_estimators": 50, "max_depth": 3}
        pipeline = build_model_pipeline(
            model_type="gradient_boosting", model_params=params
        )
        model = pipeline.named_steps["model"]
        assert model.n_estimators == 50
        assert model.max_depth == 3


class TestCalculateMetrics:
    """Tests for calculate_metrics."""

    def test_perfect_prediction(self):
        """Test metrics with perfect predictions."""
        y_true = np.array([100, 200, 300, 400])
        y_pred = np.array([100, 200, 300, 400])
        metrics = calculate_metrics(y_true, y_pred)
        assert metrics["r2"] == 1.0
        assert metrics["mae"] == 0.0
        assert metrics["rmse"] == 0.0

    def test_imperfect_prediction(self):
        """Test metrics with imperfect predictions."""
        y_true = np.array([100, 200, 300])
        y_pred = np.array([110, 190, 310])
        metrics = calculate_metrics(y_true, y_pred)
        assert metrics["r2"] < 1.0
        assert metrics["mae"] > 0
        assert metrics["rmse"] > 0

    def test_mape_calculation(self):
        """Test MAPE is calculated correctly."""
        y_true = np.array([100, 200])
        y_pred = np.array([110, 200])
        metrics = calculate_metrics(y_true, y_pred)
        expected_mape = np.mean([abs(100-110)/100, abs(200-200)/200]) * 100
        assert metrics["mape"] == pytest.approx(expected_mape, rel=1e-3)

    def test_metric_keys(self):
        """Test all expected metric keys are present."""
        metrics = calculate_metrics(np.array([1, 2]), np.array([1.1, 2.1]))
        expected_keys = {"mse", "rmse", "mae", "r2", "mape"}
        assert set(metrics.keys()) == expected_keys


class TestTrainModel:
    """Tests for train_model."""

    def test_returns_pipeline_and_results(self):
        """Test train_model returns pipeline and results dict."""
        df = generate_real_estate_data(n_samples=200, random_state=42)
        pipeline, results = train_model(df=df, model_type="gradient_boosting")
        assert pipeline is not None
        assert isinstance(results, dict)

    def test_results_structure(self):
        """Test results dictionary has expected keys."""
        df = generate_real_estate_data(n_samples=200, random_state=42)
        _, results = train_model(df=df, model_type="gradient_boosting")
        expected_keys = [
            "model_type", "train_samples", "test_samples",
            "train_metrics", "test_metrics", "cv_results",
            "feature_importance", "training_time_seconds",
        ]
        for key in expected_keys:
            assert key in results, f"Missing key: {key}"

    def test_cv_results(self):
        """Test cross-validation results are present."""
        df = generate_real_estate_data(n_samples=200, random_state=42)
        _, results = train_model(df=df, cv_folds=3)
        cv = results["cv_results"]
        assert "r2_mean" in cv
        assert "r2_std" in cv
        assert "rmse_mean" in cv
        assert len(cv["fold_scores"]) == 3

    def test_different_model_types(self):
        """Test training with different model types."""
        df = generate_real_estate_data(n_samples=200, random_state=42)
        for model_type in ["gradient_boosting", "random_forest"]:
            pipeline, results = train_model(df=df, model_type=model_type)
            assert results["model_type"] == model_type
            assert results["test_metrics"]["r2"] > 0

    def test_train_test_split_ratio(self):
        """Test that train/test split respects ratio."""
        df = generate_real_estate_data(n_samples=100, random_state=42)
        _, results = train_model(df=df, test_size=0.3)
        assert results["train_samples"] == 70
        assert results["test_samples"] == 30

    def test_metrics_ranges(self):
        """Test that metrics are in reasonable ranges."""
        df = generate_real_estate_data(n_samples=300, random_state=42)
        _, results = train_model(df=df)
        assert 0 <= results["test_metrics"]["r2"] <= 1
        assert results["test_metrics"]["rmse"] > 0
        assert results["test_metrics"]["mae"] >= 0

    def test_training_time_recorded(self):
        """Test training time is recorded."""
        df = generate_real_estate_data(n_samples=100, random_state=42)
        _, results = train_model(df=df)
        assert results["training_time_seconds"] > 0


class TestExtractFeatureImportance:
    """Tests for extract_feature_importance."""

    def test_returns_dict(self):
        """Test feature importance is returned as dict."""
        df = generate_real_estate_data(n_samples=200, random_state=42)
        pipeline, _ = train_model(df=df)
        importance = extract_feature_importance(pipeline)
        assert isinstance(importance, dict)
        assert len(importance) > 0

    def test_values_are_floats(self):
        """Test importance values are floats."""
        df = generate_real_estate_data(n_samples=200, random_state=42)
        pipeline, _ = train_model(df=df)
        importance = extract_feature_importance(pipeline)
        for v in importance.values():
            assert isinstance(v, float)
            assert v >= 0

    def test_sorted_descending(self):
        """Test importance is sorted in descending order."""
        df = generate_real_estate_data(n_samples=200, random_state=42)
        pipeline, _ = train_model(df=df)
        importance = extract_feature_importance(pipeline)
        values = list(importance.values())
        assert values == sorted(values, reverse=True)


class TestSaveAndLoadModel:
    """Tests for save_model and load_model."""

    def test_save_and_load_roundtrip(self, tmp_path):
        """Test saving and loading a model."""
        df = generate_real_estate_data(n_samples=200, random_state=42)
        pipeline, results = train_model(df=df)

        model_path = tmp_path / "model.joblib"
        metrics_path = tmp_path / "metrics.json"
        fi_path = tmp_path / "fi.csv"

        artifacts = save_model(pipeline, results, model_path, metrics_path, fi_path)

        assert artifacts["model"].exists()
        assert artifacts["metrics"].exists()
        assert artifacts["feature_importance"].exists()

        loaded = load_model(model_path)
        assert loaded is not None

    def test_load_nonexistent_model(self):
        """Test loading a non-existent model raises error."""
        with pytest.raises(FileNotFoundError):
            load_model(Path("/nonexistent/model.joblib"))

    def test_saved_model_predicts(self, tmp_path):
        """Test that a saved and loaded model can still predict."""
        df = generate_real_estate_data(n_samples=200, random_state=42)
        pipeline, results = train_model(df=df)

        model_path = tmp_path / "model.joblib"
        save_model(pipeline, results, model_path)

        loaded = load_model(model_path)
        pred1 = predict(pipeline, df.iloc[:5].drop(columns=["price"]).to_dict("records"))
        pred2 = predict(loaded, df.iloc[:5].drop(columns=["price"]).to_dict("records"))
        np.testing.assert_array_almost_equal(pred1, pred2, decimal=2)


class TestPredict:
    """Tests for predict function."""

    def test_single_dict(self):
        """Test prediction with a single dict."""
        df = generate_real_estate_data(n_samples=200, random_state=42)
        pipeline, _ = train_model(df=df)
        input_data = df.drop(columns=["price"]).iloc[0].to_dict()
        prediction = predict(pipeline, input_data)
        assert isinstance(prediction, np.ndarray)
        assert len(prediction) == 1
        assert prediction[0] > 0

    def test_list_of_dicts(self):
        """Test prediction with a list of dicts."""
        df = generate_real_estate_data(n_samples=200, random_state=42)
        pipeline, _ = train_model(df=df)
        input_list = df.drop(columns=["price"]).head(5).to_dict("records")
        predictions = predict(pipeline, input_list)
        assert len(predictions) == 5
        assert all(p > 0 for p in predictions)

    def test_dataframe(self):
        """Test prediction with DataFrame."""
        df = generate_real_estate_data(n_samples=200, random_state=42)
        pipeline, _ = train_model(df=df)
        X = df.drop(columns=["price"]).head(3)
        predictions = predict(pipeline, X)
        assert len(predictions) == 3

    def test_with_price_column(self):
        """Test prediction when price column is present."""
        df = generate_real_estate_data(n_samples=200, random_state=42)
        pipeline, _ = train_model(df=df)
        input_data = df.iloc[:2].to_dict("records")  # includes price
        predictions = predict(pipeline, input_data)
        assert len(predictions) == 2
