"""Tests for the feature engineering module."""

import pytest
import pandas as pd
import numpy as np

from src.features import (
    PropertyAgeTransformer,
    InteractionFeaturesTransformer,
    LogTransformFeatures,
    build_preprocessing_pipeline,
    engineer_features,
    prepare_data,
    save_processed_data,
)
from src.data_generator import generate_real_estate_data


class TestPropertyAgeTransformer:
    """Tests for PropertyAgeTransformer."""

    def test_transform(self):
        """Test year_built is converted to property_age."""
        df = pd.DataFrame({"year_built": [1990, 2005, 2020]})
        transformer = PropertyAgeTransformer(current_year=2024)
        result = transformer.transform(df)
        assert "property_age" in result.columns
        assert "year_built" not in result.columns
        assert result["property_age"].tolist() == [34, 19, 4]

    def test_no_year_built(self):
        """Test transformer handles missing year_built."""
        df = pd.DataFrame({"other_col": [1, 2, 3]})
        transformer = PropertyAgeTransformer()
        result = transformer.transform(df)
        assert "property_age" not in result.columns


class TestInteractionFeaturesTransformer:
    """Tests for InteractionFeaturesTransformer."""

    def test_interactions_created(self):
        """Test that interaction features are created."""
        df = pd.DataFrame({
            "square_footage": [1000, 2000],
            "location_score": [5.0, 8.0],
            "bedrooms": [3, 4],
            "bathrooms": [2.0, 2.5],
            "school_rating": [7.0, 9.0],
            "crime_rate": [3.0, 2.0],
        })
        transformer = InteractionFeaturesTransformer()
        result = transformer.transform(df)
        assert "sqft_x_location" in result.columns
        assert "room_ratio" in result.columns
        assert "school_crime_index" in result.columns

    def test_sqft_location_calculation(self):
        """Test sqft_x_location calculation."""
        df = pd.DataFrame({
            "square_footage": [1500],
            "location_score": [6.0],
            "bedrooms": [3],
            "bathrooms": [2.0],
            "school_rating": [8.0],
            "crime_rate": [2.0],
        })
        result = InteractionFeaturesTransformer().transform(df)
        assert result["sqft_x_location"].iloc[0] == 1500 * 6.0


class TestLogTransformFeatures:
    """Tests for LogTransformFeatures."""

    def test_log_features_created(self):
        """Test that log features are created."""
        df = pd.DataFrame({
            "square_footage": [1000, 2000],
            "lot_size": [5000, 10000],
            "hoa_fees": [100, 200],
            "days_on_market": [10, 30],
        })
        transformer = LogTransformFeatures()
        result = transformer.transform(df)
        assert "square_footage_log" in result.columns
        assert "lot_size_log" in result.columns

    def test_log_values(self):
        """Test log values are correct."""
        df = pd.DataFrame({"square_footage": [1000]})
        result = LogTransformFeatures().transform(df)
        expected = np.log1p(1000)
        assert np.isclose(result["square_footage_log"].iloc[0], expected)


class TestBuildPreprocessingPipeline:
    """Tests for build_preprocessing_pipeline."""

    def test_returns_pipeline(self):
        """Test that a sklearn Pipeline is returned."""
        from sklearn.pipeline import Pipeline
        pipeline = build_preprocessing_pipeline()
        assert isinstance(pipeline, Pipeline)

    def test_with_all_steps(self):
        """Test pipeline includes all requested steps."""
        pipeline = build_preprocessing_pipeline(
            apply_log_transform=True,
            apply_interactions=True,
            apply_age_transform=True,
        )
        step_names = [name for name, _ in pipeline.steps]
        assert "age_transform" in step_names
        assert "log_transform" in step_names
        assert "interactions" in step_names

    def test_without_log_transform(self):
        """Test pipeline without log transform."""
        pipeline = build_preprocessing_pipeline(apply_log_transform=False)
        step_names = [name for name, _ in pipeline.steps]
        assert "log_transform" not in step_names


class TestEngineerFeatures:
    """Tests for engineer_features."""

    def test_property_age_added(self):
        """Test property_age feature is added."""
        df = generate_real_estate_data(n_samples=50, random_state=42)
        result = engineer_features(df)
        assert "property_age" in result.columns
        assert (result["property_age"] >= 0).all()

    def test_property_age_not_leaked(self):
        """Test that target-derived features are not created during prediction."""
        df = generate_real_estate_data(n_samples=50, random_state=42)
        result = engineer_features(df)
        # price_per_sqft is not created to avoid data leakage
        assert "price_per_sqft" not in result.columns
        # property_age should still be created
        assert "property_age" in result.columns

    def test_room_ratio_added(self):
        """Test room_ratio feature is added."""
        df = generate_real_estate_data(n_samples=50, random_state=42)
        result = engineer_features(df)
        assert "room_ratio" in result.columns

    def test_total_rooms_added(self):
        """Test total_rooms feature is added."""
        df = generate_real_estate_data(n_samples=50, random_state=42)
        result = engineer_features(df)
        assert "total_rooms" in result.columns

    def test_garage_premium_added(self):
        """Test garage_premium feature is added."""
        df = generate_real_estate_data(n_samples=50, random_state=42)
        result = engineer_features(df)
        assert "garage_premium" in result.columns

    def test_preserves_original_columns(self):
        """Test original columns are preserved."""
        df = generate_real_estate_data(n_samples=50, random_state=42)
        result = engineer_features(df)
        for col in df.columns:
            assert col in result.columns


class TestPrepareData:
    """Tests for prepare_data."""

    def test_basic_split(self):
        """Test basic X/y split."""
        df = generate_real_estate_data(n_samples=50, random_state=42)
        X, y = prepare_data(df)
        assert "price" not in X.columns
        assert isinstance(y, pd.Series)
        assert len(X) == len(y) == 50

    def test_drop_columns(self):
        """Test dropping additional columns."""
        df = generate_real_estate_data(n_samples=50, random_state=42)
        X, y = prepare_data(df, drop_columns=["lot_size"])
        assert "price" not in X.columns
        assert "lot_size" not in X.columns

    def test_missing_target(self):
        """Test error when target column is missing."""
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        with pytest.raises(ValueError):
            prepare_data(df, target_column="price")

    def test_return_types(self):
        """Test correct return types."""
        df = generate_real_estate_data(n_samples=50, random_state=42)
        X, y = prepare_data(df)
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)


class TestSaveProcessedData:
    """Tests for save_processed_data."""

    def test_save_and_load(self, tmp_path):
        """Test saving and loading processed data."""
        df = generate_real_estate_data(n_samples=20, random_state=42)
        df = engineer_features(df)
        path = tmp_path / "processed.csv"
        result_path = save_processed_data(df, path=path)
        assert result_path.exists()
        loaded = pd.read_csv(result_path)
        pd.testing.assert_frame_equal(df.reset_index(drop=True), loaded)

    def test_default_path(self, tmp_path, monkeypatch):
        """Test saving to default path."""
        from src import config
        df = generate_real_estate_data(n_samples=20, random_state=42)
        monkeypatch.setattr(config, "PROCESSED_DATA_PATH", tmp_path / "proc.csv")
        result_path = save_processed_data(df)
        assert result_path.exists()
