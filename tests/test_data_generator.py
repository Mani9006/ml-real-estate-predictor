"""Tests for the data generator module."""

import pytest
import pandas as pd
import numpy as np

from src.data_generator import generate_real_estate_data, validate_data


class TestDataGenerator:
    """Test suite for data generation."""

    def test_default_generation(self):
        """Test generating default number of samples."""
        df = generate_real_estate_data(n_samples=100, random_state=42)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 100
        assert "price" in df.columns

    def test_columns_present(self):
        """Test that all expected columns are present."""
        df = generate_real_estate_data(n_samples=50, random_state=42)
        expected = [
            "property_type", "city_tier", "square_footage", "bedrooms",
            "bathrooms", "lot_size", "year_built", "garage_spaces",
            "distance_to_center", "location_score", "school_rating",
            "hoa_fees", "condition", "crime_rate", "days_on_market", "price",
        ]
        for col in expected:
            assert col in df.columns, f"Missing column: {col}"

    def test_property_types(self):
        """Test that property types are valid."""
        df = generate_real_estate_data(n_samples=200, random_state=42)
        valid_types = {"Single Family", "Condo", "Townhouse", "Multi-Family"}
        assert set(df["property_type"].unique()).issubset(valid_types)

    def test_price_range(self):
        """Test that generated prices are within reasonable bounds."""
        df = generate_real_estate_data(n_samples=500, random_state=42)
        assert df["price"].min() >= 50_000
        assert df["price"].max() <= 3_000_000
        assert df["price"].min() > 0

    def test_no_nulls(self):
        """Test that no null values are present."""
        df = generate_real_estate_data(n_samples=100, random_state=42)
        assert df.isnull().sum().sum() == 0

    def test_square_footage_positive(self):
        """Test all square footage values are positive."""
        df = generate_real_estate_data(n_samples=100, random_state=42)
        assert (df["square_footage"] > 0).all()

    def test_year_built_range(self):
        """Test year built is within historical range."""
        df = generate_real_estate_data(n_samples=100, random_state=42)
        assert df["year_built"].min() >= 1880
        assert df["year_built"].max() <= 2024

    def test_bedrooms_positive(self):
        """Test bedrooms are positive integers."""
        df = generate_real_estate_data(n_samples=100, random_state=42)
        assert (df["bedrooms"] >= 1).all()
        assert df["bedrooms"].dtype in (np.int64, np.int32)

    def test_reproducibility(self):
        """Test that same seed produces same data."""
        df1 = generate_real_estate_data(n_samples=100, random_state=42)
        df2 = generate_real_estate_data(n_samples=100, random_state=42)
        pd.testing.assert_frame_equal(df1, df2)

    def test_invalid_n_samples(self):
        """Test that invalid n_samples raises ValueError."""
        with pytest.raises(ValueError):
            generate_real_estate_data(n_samples=0)
        with pytest.raises(ValueError):
            generate_real_estate_data(n_samples=-10)

    def test_large_dataset(self):
        """Test generation of a large dataset."""
        df = generate_real_estate_data(n_samples=5000, random_state=42)
        assert len(df) == 5000
        assert len(df.columns) == 16


class TestValidateData:
    """Test suite for data validation."""

    def test_valid_data(self):
        """Test validation passes for correctly generated data."""
        df = generate_real_estate_data(n_samples=50, random_state=42)
        is_valid, errors = validate_data(df)
        assert is_valid
        assert len(errors) == 0

    def test_missing_column(self):
        """Test validation catches missing columns."""
        df = generate_real_estate_data(n_samples=50, random_state=42)
        df = df.drop(columns=["price"])
        is_valid, errors = validate_data(df)
        assert not is_valid
        assert any("price" in err for err in errors)

    def test_negative_prices(self):
        """Test validation catches negative prices."""
        df = generate_real_estate_data(n_samples=50, random_state=42)
        df.loc[0, "price"] = -1000
        is_valid, errors = validate_data(df)
        assert not is_valid
        assert any("Negative" in err for err in errors)

    def test_empty_dataframe(self):
        """Test validation catches empty DataFrame."""
        df = pd.DataFrame()
        is_valid, errors = validate_data(df)
        assert not is_valid

    def test_save_to_file(self, tmp_path):
        """Test saving data to a file."""
        save_path = tmp_path / "test_data.csv"
        df = generate_real_estate_data(n_samples=50, random_state=42, save_path=save_path)
        assert save_path.exists()
        loaded = pd.read_csv(save_path)
        pd.testing.assert_frame_equal(df, loaded)
