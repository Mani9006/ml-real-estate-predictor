"""
Machine learning model training pipeline for Real Estate Price Predictor.

Handles train/test splitting, cross-validation, model training with
Gradient Boosting and Random Forest, hyperparameter tuning support,
metric tracking, and model serialization.
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.config import (
    CROSS_VALIDATION_FOLDS,
    DEFAULT_SEED,
    FEATURE_IMPORTANCE_PATH,
    METRICS_PATH,
    MODEL_PARAMS,
    MODEL_PATH,
    MODELS_DIR,
    PREPROCESSOR_PATH,
    RAW_DATA_PATH,
    TRAIN_TEST_SPLIT_RATIO,
)
from src.features import engineer_features, prepare_data

logger = logging.getLogger(__name__)

# Feature categories for column transformer
CATEGORICAL_FEATURES: List[str] = ["property_type", "city_tier"]
NUMERICAL_FEATURES: List[str] = [
    "square_footage", "bedrooms", "bathrooms", "lot_size",
    "year_built", "garage_spaces", "distance_to_center",
    "location_score", "school_rating", "hoa_fees",
    "condition", "crime_rate", "days_on_market",
]


def build_model_pipeline(
    model_type: str = "gradient_boosting",
    model_params: Optional[Dict[str, Any]] = None,
) -> Pipeline:
    """Build a full ML pipeline with preprocessing and a regressor.

    Args:
        model_type: Type of model ('gradient_boosting' or 'random_forest').
        model_params: Optional dict of model hyperparameters.

    Returns:
        A sklearn Pipeline with preprocessing and model steps.

    Raises:
        ValueError: If an unsupported model_type is provided.
    """
    # Preprocessing: encode categoricals, scale numericals
    categorical_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    numerical_pipeline = Pipeline([
        ("scaler", RobustScaler()),
    ])

    preprocessor = ColumnTransformer([
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ("num", numerical_pipeline, NUMERICAL_FEATURES),
    ], remainder="passthrough")

    # Model selection
    params = model_params or MODEL_PARAMS.copy()
    params.setdefault("random_state", DEFAULT_SEED)

    if model_type == "gradient_boosting":
        # Remove params not applicable to GradientBoostingRegressor
        gb_params = {k: v for k, v in params.items() if k != "n_jobs"}
        gb_params.setdefault("n_estimators", 200)
        gb_params.setdefault("max_depth", 5)
        gb_params.setdefault("learning_rate", 0.1)
        gb_params.setdefault("min_samples_split", 4)
        gb_params.setdefault("min_samples_leaf", 2)
        model = GradientBoostingRegressor(**gb_params)
    elif model_type == "random_forest":
        model = RandomForestRegressor(**params)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    logger.info("Built %s pipeline with params: %s", model_type, params)
    return pipeline


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Calculate regression evaluation metrics.

    Args:
        y_true: Ground truth target values.
        y_pred: Predicted target values.

    Returns:
        Dictionary of metric names to values.
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100)

    metrics = {
        "mse": round(mse, 2),
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "r2": round(r2, 4),
        "mape": round(mape, 2),
    }
    return metrics


def train_model(
    df: Optional[pd.DataFrame] = None,
    data_path: Optional[Path] = None,
    model_type: str = "gradient_boosting",
    model_params: Optional[Dict[str, Any]] = None,
    test_size: float = TRAIN_TEST_SPLIT_RATIO,
    cv_folds: int = CROSS_VALIDATION_FOLDS,
    random_state: int = DEFAULT_SEED,
    drop_columns: Optional[List[str]] = None,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Train a real estate price prediction model.

    Args:
        df: Input DataFrame. If None, loads from data_path.
        data_path: Path to raw CSV data.
        model_type: Type of model to train.
        model_params: Optional model hyperparameters.
        test_size: Fraction of data for testing.
        cv_folds: Number of cross-validation folds.
        random_state: Random seed.
        drop_columns: Additional columns to drop before training.

    Returns:
        Tuple of (trained_pipeline, results_dict).
    """
    start_time = time.time()

    # Load data
    if df is None:
        path = data_path or RAW_DATA_PATH
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")
        df = pd.read_csv(path)

    # Feature engineering
    df = engineer_features(df)

    # Prepare features and target
    X, y = prepare_data(df, target_column="price", drop_columns=drop_columns)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    logger.info(
        "Train set: %s, Test set: %s", X_train.shape, X_test.shape
    )

    # Build and train pipeline
    pipeline = build_model_pipeline(model_type=model_type, model_params=model_params)
    pipeline.fit(X_train, y_train)

    # Predictions
    y_train_pred = pipeline.predict(X_train)
    y_test_pred = pipeline.predict(X_test)

    # Metrics
    train_metrics = calculate_metrics(y_train.values, y_train_pred)
    test_metrics = calculate_metrics(y_test.values, y_test_pred)

    # Cross-validation on training set
    logger.info("Running %d-fold cross-validation...", cv_folds)
    cv_scores = cross_val_score(
        pipeline, X_train, y_train,
        cv=cv_folds, scoring="r2", n_jobs=-1
    )
    cv_rmse_scores = -cross_val_score(
        pipeline, X_train, y_train,
        cv=cv_folds, scoring="neg_root_mean_squared_error", n_jobs=-1
    )

    cv_results = {
        "r2_mean": round(float(np.mean(cv_scores)), 4),
        "r2_std": round(float(np.std(cv_scores)), 4),
        "rmse_mean": round(float(np.mean(cv_rmse_scores)), 2),
        "rmse_std": round(float(np.std(cv_rmse_scores)), 2),
        "fold_scores": [round(float(s), 4) for s in cv_scores],
    }

    # Feature importance
    feature_importance = extract_feature_importance(pipeline)

    elapsed = round(time.time() - start_time, 2)

    results = {
        "model_type": model_type,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "cv_results": cv_results,
        "feature_importance": feature_importance,
        "training_time_seconds": elapsed,
    }

    logger.info(
        "Training complete in %ss. Test R2=%.4f, Test RMSE=%.2f",
        elapsed, test_metrics["r2"], test_metrics["rmse"]
    )

    return pipeline, results


def extract_feature_importance(pipeline: Pipeline) -> Dict[str, float]:
    """Extract feature importance from a trained pipeline.

    Args:
        pipeline: Trained sklearn Pipeline.

    Returns:
        Dictionary of feature names to importance scores.
    """
    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocessor"]

    # Get feature names from preprocessor
    try:
        feature_names = preprocessor.get_feature_names_out()
    except AttributeError:
        # Fallback for older sklearn versions
        cat_features = []
        for name, transformer, cols in preprocessor.transformers_:
            if name == "cat":
                cat_features = list(
                    transformer.named_steps["onehot"].get_feature_names_out(cols)
                )
        feature_names = list(cat_features) + NUMERICAL_FEATURES

    importance = getattr(model, "feature_importances_", None)
    if importance is None:
        return {}

    importance_dict = {
        name: round(float(imp), 4)
        for name, imp in zip(feature_names, importance)
    }
    # Sort by importance descending
    importance_dict = dict(
        sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
    )
    return importance_dict


def save_model(
    pipeline: Pipeline,
    results: Dict[str, Any],
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    feature_importance_path: Path = FEATURE_IMPORTANCE_PATH,
) -> Dict[str, Path]:
    """Save trained model and results to disk.

    Args:
        pipeline: Trained sklearn Pipeline.
        results: Dictionary of training results.
        model_path: Path to save the model.
        metrics_path: Path to save metrics JSON.
        feature_importance_path: Path to save feature importance CSV.

    Returns:
        Dictionary of artifact types to file paths.
    """
    model_path.parent.mkdir(parents=True, exist_ok=True)

    # Save model
    joblib.dump(pipeline, model_path)
    logger.info("Model saved to %s", model_path)

    # Save metrics (without numpy types)
    metrics_serializable = {
        k: v for k, v in results.items()
        if k != "feature_importance"
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_serializable, f, indent=2, default=str)
    logger.info("Metrics saved to %s", metrics_path)

    # Save feature importance
    if results.get("feature_importance"):
        fi_df = pd.DataFrame([
            {"feature": k, "importance": v}
            for k, v in results["feature_importance"].items()
        ])
        fi_df.to_csv(feature_importance_path, index=False)
        logger.info("Feature importance saved to %s", feature_importance_path)

    return {
        "model": model_path,
        "metrics": metrics_path,
        "feature_importance": feature_importance_path,
    }


def load_model(model_path: Union[Path, str] = MODEL_PATH) -> Pipeline:
    """Load a trained model from disk.

    Args:
        model_path: Path to the saved model file.

    Returns:
        The loaded sklearn Pipeline.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    pipeline = joblib.load(model_path)
    logger.info("Model loaded from %s", model_path)
    return pipeline


def predict(
    pipeline: Pipeline,
    input_data: Union[Dict[str, Any], pd.DataFrame, List[Dict[str, Any]]],
) -> np.ndarray:
    """Make predictions using a trained pipeline.

    Args:
        pipeline: Trained sklearn Pipeline.
        input_data: Input data as dict, DataFrame, or list of dicts.

    Returns:
        Array of predicted prices.
    """
    if isinstance(input_data, dict):
        df = pd.DataFrame([input_data])
    elif isinstance(input_data, list):
        df = pd.DataFrame(input_data)
    else:
        df = input_data.copy()

    # Apply feature engineering if raw features are present
    df = engineer_features(df)

    # Drop target if present
    if "price" in df.columns:
        df = df.drop(columns=["price"])

    predictions = pipeline.predict(df)
    return predictions


def main() -> None:
    """CLI entry point for model training."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    if not RAW_DATA_PATH.exists():
        logger.error("Data not found at %s. Run data_generator.py first.", RAW_DATA_PATH)
        return

    # Train with both model types
    for model_type in ["gradient_boosting", "random_forest"]:
        logger.info("=" * 50)
        logger.info("Training %s model", model_type)
        logger.info("=" * 50)

        pipeline, results = train_model(model_type=model_type)
        artifacts = save_model(
            pipeline, results,
            model_path=MODELS_DIR / f"real_estate_{model_type}.joblib",
            metrics_path=MODELS_DIR / f"metrics_{model_type}.json",
            feature_importance_path=MODELS_DIR / f"feature_importance_{model_type}.csv",
        )

        logger.info("Artifacts saved: %s", artifacts)
        logger.info("Test R2: %.4f", results["test_metrics"]["r2"])
        logger.info("Test RMSE: %.2f", results["test_metrics"]["rmse"])


if __name__ == "__main__":
    main()
