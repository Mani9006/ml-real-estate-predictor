"""
Feature engineering module for Real Estate Price Predictor.

Provides data preprocessing, feature transformations, and pipeline construction
for preparing raw real estate data for machine learning.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from src.config import PREPROCESSOR_PATH, PROCESSED_DATA_PATH

logger = logging.getLogger(__name__)

# Column categories
CATEGORICAL_FEATURES: List[str] = ["property_type", "city_tier"]
NUMERICAL_FEATURES: List[str] = [
    "square_footage", "bedrooms", "bathrooms", "lot_size",
    "year_built", "garage_spaces", "distance_to_center",
    "location_score", "school_rating", "hoa_fees",
    "condition", "crime_rate", "days_on_market",
]
TARGET_COLUMN: str = "price"


class PropertyAgeTransformer(BaseEstimator, TransformerMixin):
    """Transform year_built into property_age as of current year."""

    def __init__(self, current_year: int = 2024) -> None:
        self.current_year = current_year

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> "PropertyAgeTransformer":
        """Fit method (no-op)."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform year_built to property_age."""
        X_transformed = X.copy()
        if "year_built" in X_transformed.columns:
            X_transformed["property_age"] = self.current_year - X_transformed["year_built"]
            X_transformed = X_transformed.drop(columns=["year_built"])
        return X_transformed


class InteractionFeaturesTransformer(BaseEstimator, TransformerMixin):
    """Create interaction features from numerical columns."""

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> "InteractionFeaturesTransformer":
        """Fit method (no-op)."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Add interaction features."""
        X_transformed = X.copy()
        if "square_footage" in X_transformed.columns and "location_score" in X_transformed.columns:
            X_transformed["sqft_x_location"] = (
                X_transformed["square_footage"] * X_transformed["location_score"]
            )
        if "bedrooms" in X_transformed.columns and "bathrooms" in X_transformed.columns:
            X_transformed["room_ratio"] = (
                X_transformed["bedrooms"] / X_transformed["bathrooms"].replace(0, 0.5)
            )
        if "school_rating" in X_transformed.columns and "crime_rate" in X_transformed.columns:
            X_transformed["school_crime_index"] = (
                X_transformed["school_rating"] / (X_transformed["crime_rate"] + 0.1)
            )
        return X_transformed


class LogTransformFeatures(BaseEstimator, TransformerMixin):
    """Apply log1p transform to skewed numerical features."""

    SKEWED_FEATURES: List[str] = ["square_footage", "lot_size", "hoa_fees", "days_on_market"]

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> "LogTransformFeatures":
        """Fit method (no-op)."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply log1p to skewed features."""
        X_transformed = X.copy()
        for col in self.SKEWED_FEATURES:
            if col in X_transformed.columns:
                X_transformed[f"{col}_log"] = np.log1p(
                    X_transformed[col].clip(lower=0)
                )
        return X_transformed


def build_preprocessing_pipeline(
    apply_log_transform: bool = True,
    apply_interactions: bool = True,
    apply_age_transform: bool = True,
    scaler_type: str = "robust",
) -> Pipeline:
    """Build a feature preprocessing pipeline.

    Args:
        apply_log_transform: Whether to apply log transform to skewed features.
        apply_interactions: Whether to create interaction features.
        apply_age_transform: Whether to transform year_built to property_age.
        scaler_type: Scaler to use ('robust', 'standard', or None).

    Returns:
        A sklearn Pipeline for preprocessing.
    """
    steps = []

    if apply_age_transform:
        steps.append(("age_transform", PropertyAgeTransformer()))

    if apply_log_transform:
        steps.append(("log_transform", LogTransformFeatures()))

    if apply_interactions:
        steps.append(("interactions", InteractionFeaturesTransformer()))

    if scaler_type == "robust":
        scaler = RobustScaler()
    elif scaler_type == "standard":
        scaler = StandardScaler()
    else:
        scaler = None

    # We build the pipeline steps; the actual column transformer
    # is constructed in the full pipeline after feature creation.
    pipeline = Pipeline(steps)
    return pipeline


def build_full_pipeline(
    preprocessing_pipeline: Pipeline,
    scaler_type: str = "robust",
) -> ColumnTransformer:
    """Build a full ColumnTransformer combining preprocessing with scaling.

    This function extracts the feature columns after preprocessing to build
    the appropriate transformers for categorical and numerical features.

    Args:
        preprocessing_pipeline: Pipeline with custom transformers.
        scaler_type: Type of scaler for numerical features.

    Returns:
        A fitted ColumnTransformer ready for training integration.
    """
    # Categorical encoder pipeline
    categorical_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    if scaler_type == "robust":
        num_scaler = RobustScaler()
    elif scaler_type == "standard":
        num_scaler = StandardScaler()
    else:
        num_scaler = "passthrough"

    numerical_pipeline = Pipeline([
        ("scaler", num_scaler),
    ])

    full_transformer = ColumnTransformer([
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ("num", numerical_pipeline, NUMERICAL_FEATURES),
    ], remainder="passthrough")

    return full_transformer


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature engineering steps to a DataFrame.

    Args:
        df: Raw input DataFrame.

    Returns:
        DataFrame with engineered features.
    """
    df = df.copy()

    # Property age
    if "year_built" in df.columns:
        df["property_age"] = 2024 - df["year_built"]

    # Room ratio
    if "bedrooms" in df.columns and "bathrooms" in df.columns:
        df["room_ratio"] = (df["bedrooms"] / df["bathrooms"].replace(0, 0.5)).round(2)

    # Interaction: square footage * location score
    if "square_footage" in df.columns and "location_score" in df.columns:
        df["sqft_x_location"] = df["square_footage"] * df["location_score"]

    # Interaction: school rating vs crime rate
    if "school_rating" in df.columns and "crime_rate" in df.columns:
        df["school_crime_index"] = (df["school_rating"] / (df["crime_rate"] + 0.1)).round(2)

    # Total rooms
    if "bedrooms" in df.columns and "bathrooms" in df.columns:
        df["total_rooms"] = df["bedrooms"] + df["bathrooms"]

    # Garage premium score
    if "garage_spaces" in df.columns and "condition" in df.columns:
        df["garage_premium"] = df["garage_spaces"] * df["condition"]

    return df


def prepare_data(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    drop_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Prepare data for training by separating features and target.

    Args:
        df: Input DataFrame with all columns.
        target_column: Name of the target column.
        drop_columns: Additional columns to drop from features.

    Returns:
        Tuple of (X, y) where X is the feature DataFrame and y is the target Series.
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in DataFrame")

    y = df[target_column]
    X = df.drop(columns=[target_column])

    extra_drops = drop_columns or []
    # Drop any auxiliary columns not meant for training
    for col in extra_drops:
        if col in X.columns:
            X = X.drop(columns=[col])

    logger.info("Prepared data: X shape=%s, y shape=%s", X.shape, y.shape)
    return X, y


def save_processed_data(
    df: pd.DataFrame,
    path: Optional[Path] = None,
) -> Path:
    """Save processed data to CSV.

    Args:
        df: Processed DataFrame.
        path: Output path. Defaults to PROCESSED_DATA_PATH.

    Returns:
        Path to saved file.
    """
    output_path = path or PROCESSED_DATA_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved processed data to %s", output_path)
    return output_path


def main() -> None:
    """CLI entry for feature engineering demonstration."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    if not RAW_DATA_PATH.exists():
        logger.error("Raw data not found at %s. Run data_generator.py first.", RAW_DATA_PATH)
        return

    df = pd.read_csv(RAW_DATA_PATH)
    df_engineered = engineer_features(df)
    save_processed_data(df_engineered)
    logger.info("Feature engineering complete. Shape: %s", df_engineered.shape)


if __name__ == "__main__":
    main()
