"""Configuration constants for the Real Estate Price Predictor."""

import os
from pathlib import Path

# Base paths
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
MODELS_DIR: Path = BASE_DIR / "models"
DOCS_DIR: Path = BASE_DIR / "docs"

# Ensure directories exist
for directory in (DATA_DIR, MODELS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# Data generation defaults
DEFAULT_SAMPLE_COUNT: int = 600
DEFAULT_SEED: int = 42

# Data file paths
RAW_DATA_PATH: Path = DATA_DIR / "real_estate_raw.csv"
PROCESSED_DATA_PATH: Path = DATA_DIR / "real_estate_processed.csv"

# Model artifacts
MODEL_PATH: Path = MODELS_DIR / "real_estate_model.joblib"
PREPROCESSOR_PATH: Path = MODELS_DIR / "preprocessor.joblib"
METRICS_PATH: Path = MODELS_DIR / "metrics.json"
FEATURE_IMPORTANCE_PATH: Path = MODELS_DIR / "feature_importance.csv"

# Training configuration
TRAIN_TEST_SPLIT_RATIO: float = 0.2
CROSS_VALIDATION_FOLDS: int = 5
RANDOM_STATE: int = 42

# Model hyperparameters
MODEL_PARAMS: dict = {
    "n_estimators": 200,
    "max_depth": 15,
    "min_samples_split": 4,
    "min_samples_leaf": 2,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

# API configuration
API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
API_PORT: int = int(os.getenv("API_PORT", "8000"))
API_DEBUG: bool = os.getenv("API_DEBUG", "False").lower() == "true"

# Logging
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
