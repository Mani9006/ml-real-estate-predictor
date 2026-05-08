"""
Synthetic real estate data generator.

Generates realistic housing data with features such as square footage,
bedrooms, location scores, year built, and neighborhood quality.
The price is derived from a realistic pricing formula with noise.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from src.config import DEFAULT_SAMPLE_COUNT, DEFAULT_SEED, RAW_DATA_PATH

logger = logging.getLogger(__name__)


def generate_real_estate_data(
    n_samples: int = DEFAULT_SAMPLE_COUNT,
    random_state: int = DEFAULT_SEED,
    save_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Generate synthetic real estate data with realistic price correlations.

    Args:
        n_samples: Number of samples to generate. Must be positive.
        random_state: Random seed for reproducibility.
        save_path: Optional path to save the generated CSV.

    Returns:
        DataFrame with real estate features and target price.

    Raises:
        ValueError: If n_samples is not a positive integer.
    """
    if not isinstance(n_samples, int) or n_samples < 1:
        raise ValueError(f"n_samples must be a positive integer, got {n_samples}")

    rng = np.random.RandomState(random_state)
    logger.info("Generating %d real estate samples with seed %d", n_samples, random_state)

    # Property type influences base price and other features
    property_types = ["Single Family", "Condo", "Townhouse", "Multi-Family"]
    type_weights = [0.50, 0.25, 0.15, 0.10]
    property_type = rng.choice(property_types, size=n_samples, p=type_weights)

    # Location score (1-10) skewed toward average neighborhoods
    location_score = np.clip(
        rng.normal(loc=6.0, scale=1.8, size=n_samples), 1.0, 10.0
    ).round(1)

    # City tier (1=metro, 2=urban, 3=suburban, 4=rural)
    city_tier = rng.choice([1, 2, 3, 4], size=n_samples, p=[0.20, 0.35, 0.30, 0.15])

    # Square footage depends on property type
    sqft_base = np.where(
        property_type == "Single Family", 2200,
        np.where(
            property_type == "Condo", 1050,
            np.where(property_type == "Townhouse", 1600, 2800)
        )
    )
    square_footage = np.clip(
        (sqft_base + rng.normal(0, 400, size=n_samples)).astype(int), 400, 8000
    )

    # Bedrooms and bathrooms correlated with square footage
    bedrooms = np.clip(
        (square_footage / 650 + rng.normal(0, 0.8, size=n_samples)).astype(int), 1, 7
    )
    bathrooms = np.clip(
        (bedrooms * 0.75 + rng.normal(0, 0.5, size=n_samples)).round(1), 1.0, 6.0
    )

    # Lot size (sqft) - mainly for single family and townhouse
    lot_size = np.where(
        property_type == "Condo", rng.normal(0, 100, size=n_samples),
        square_footage * rng.uniform(2.5, 8.0, size=n_samples)
    ).astype(int)
    lot_size = np.clip(lot_size, 0, 50000)

    # Year built (1880-2024) with more weight toward modern homes
    year_weights = np.concatenate([
        np.linspace(0.01, 0.05, 80),   # 1880-1959
        np.linspace(0.06, 0.20, 40),   # 1960-1999
        np.linspace(0.22, 0.40, 25),   # 2000-2024
    ])
    year_built = rng.choice(np.arange(1880, 2025), size=n_samples, p=year_weights / year_weights.sum())

    # Garage spaces (0-3)
    garage_spaces = np.where(
        property_type == "Condo", rng.choice([0, 1, 2], size=n_samples, p=[0.5, 0.4, 0.1]),
        rng.choice([0, 1, 2, 3], size=n_samples, p=[0.05, 0.25, 0.45, 0.25])
    )

    # Distance to city center (miles)
    distance_to_center = np.clip(
        rng.gamma(shape=2.0, scale=5.0, size=n_samples), 0.5, 60.0
    ).round(1)

    # School rating (1-10)
    school_rating = np.clip(
        rng.normal(loc=6.5, scale=1.5, size=n_samples), 1.0, 10.0
    ).round(1)

    # HOA fees per month
    hoa_fees = np.where(
        property_type == "Single Family", rng.exponential(50, size=n_samples),
        np.where(
            property_type == "Condo", 200 + rng.exponential(150, size=n_samples),
            np.where(property_type == "Townhouse", 100 + rng.exponential(80, size=n_samples), 0)
        )
    ).astype(int)
    hoa_fees = np.clip(hoa_fees, 0, 1200)

    # Property condition (1=poor, 5=excellent)
    condition = rng.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.03, 0.12, 0.35, 0.35, 0.15])

    # Crime rate index (1-10, 10 being highest crime)
    crime_rate = np.clip(
        11 - location_score + rng.normal(0, 1.0, size=n_samples), 1.0, 10.0
    ).round(1)

    # Days on market
    days_on_market = np.clip(
        rng.gamma(shape=3.0, scale=15.0, size=n_samples), 0, 300
    ).astype(int)

    # ============================
    # Price calculation formula
    # ============================
    base_price = 150_000

    # Price per sqft varies by city tier and location
    price_per_sqft = (
        120 * (city_tier == 1) +
        90 * (city_tier == 2) +
        65 * (city_tier == 3) +
        40 * (city_tier == 4)
    ).astype(float)
    price_per_sqft *= (0.8 + 0.04 * location_score)

    # Main price components
    price = (
        base_price
        + square_footage * price_per_sqft
        + bedrooms * 15_000
        + bathrooms * 10_000
        + garage_spaces * 8_000
        - hoa_fees * 100
        + school_rating * 5_000
        - distance_to_center * 1_500
        + (year_built - 1950) * 800
        + (condition - 3) * 12_000
        - crime_rate * 5_000
        - days_on_market * 50
    )

    # Lot size bonus (only for non-condo)
    lot_bonus = np.where(property_type != "Condo", np.clip(lot_size * 2.5, 0, 150_000), 0)
    price += lot_bonus

    # Property type adjustments
    type_adjustment = np.where(
        property_type == "Single Family", 0,
        np.where(property_type == "Condo", -25_000, 0)
    )
    price += type_adjustment

    # Add noise
    noise = rng.normal(0, price * 0.08)
    price = np.clip(price + noise, 50_000, 3_000_000).astype(int)

    # Assemble DataFrame
    df = pd.DataFrame({
        "property_type": property_type,
        "city_tier": city_tier,
        "square_footage": square_footage,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "lot_size": lot_size,
        "year_built": year_built,
        "garage_spaces": garage_spaces,
        "distance_to_center": distance_to_center,
        "location_score": location_score,
        "school_rating": school_rating,
        "hoa_fees": hoa_fees,
        "condition": condition,
        "crime_rate": crime_rate,
        "days_on_market": days_on_market,
        "price": price,
    })

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
        logger.info("Saved %d rows to %s", len(df), save_path)

    logger.info("Data generation complete. Shape: %s", df.shape)
    return df


def validate_data(df: pd.DataFrame) -> Tuple[bool, list]:
    """Validate the generated real estate dataset.

    Args:
        df: The DataFrame to validate.

    Returns:
        Tuple of (is_valid, list of error messages).
    """
    errors = []

    required_columns = [
        "property_type", "city_tier", "square_footage", "bedrooms",
        "bathrooms", "lot_size", "year_built", "garage_spaces",
        "distance_to_center", "location_score", "school_rating",
        "hoa_fees", "condition", "crime_rate", "days_on_market", "price",
    ]

    for col in required_columns:
        if col not in df.columns:
            errors.append(f"Missing required column: {col}")

    if df.empty:
        errors.append("DataFrame is empty")
        is_valid = len(errors) == 0
        return is_valid, errors

    # Check for missing columns before accessing them
    missing_cols = [c for c in required_columns if c not in df.columns]
    if missing_cols:
        is_valid = False
        return is_valid, errors

    if (df["price"] < 0).any():
        errors.append("Negative prices detected")

    if df["square_footage"].min() < 100:
        errors.append("Unrealistically small square footage detected")

    if df["year_built"].min() < 1800 or df["year_built"].max() > 2030:
        errors.append("Suspicious year_built values detected")

    is_valid = len(errors) == 0
    return is_valid, errors


def main() -> None:
    """CLI entry point for data generation."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    df = generate_real_estate_data(n_samples=DEFAULT_SAMPLE_COUNT, save_path=RAW_DATA_PATH)
    is_valid, errors = validate_data(df)
    if not is_valid:
        logger.error("Data validation failed: %s", errors)
        raise RuntimeError(f"Data validation failed: {errors}")
    logger.info("Data validation passed. %d samples ready.", len(df))


if __name__ == "__main__":
    main()
