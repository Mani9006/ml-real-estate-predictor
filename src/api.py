"""
FastAPI prediction endpoint for Real Estate Price Predictor.

Provides a REST API for making real estate price predictions
using a trained model loaded from disk.
"""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from sklearn.pipeline import Pipeline

from src.config import API_DEBUG, API_HOST, API_PORT, MODEL_PATH
from src.model import load_model, predict

logger = logging.getLogger(__name__)

# Global model instance
_model: Optional[Pipeline] = None


class PredictionRequest(BaseModel):
    """Request schema for a single property prediction."""

    property_type: str = Field(..., description="Type of property (Single Family, Condo, Townhouse, Multi-Family)")
    city_tier: int = Field(..., ge=1, le=4, description="City tier: 1=metro, 2=urban, 3=suburban, 4=rural")
    square_footage: float = Field(..., gt=0, description="Total square footage of the property")
    bedrooms: int = Field(..., ge=1, le=10, description="Number of bedrooms")
    bathrooms: float = Field(..., ge=1.0, le=10.0, description="Number of bathrooms")
    lot_size: float = Field(0, ge=0, description="Lot size in square feet")
    year_built: int = Field(..., ge=1800, le=2030, description="Year the property was built")
    garage_spaces: int = Field(0, ge=0, le=5, description="Number of garage spaces")
    distance_to_center: float = Field(..., gt=0, description="Distance to city center in miles")
    location_score: float = Field(..., ge=1.0, le=10.0, description="Location quality score 1-10")
    school_rating: float = Field(..., ge=1.0, le=10.0, description="School district rating 1-10")
    hoa_fees: float = Field(0, ge=0, description="Monthly HOA fees in dollars")
    condition: int = Field(3, ge=1, le=5, description="Property condition: 1=poor to 5=excellent")
    crime_rate: float = Field(..., ge=1.0, le=10.0, description="Crime rate index 1-10 (10=highest)")
    days_on_market: int = Field(0, ge=0, description="Days the property has been on market")

    @field_validator("property_type")
    @classmethod
    def validate_property_type(cls, v: str) -> str:
        valid_types = {"Single Family", "Condo", "Townhouse", "Multi-Family"}
        if v not in valid_types:
            raise ValueError(f"property_type must be one of {valid_types}")
        return v


class BatchPredictionRequest(BaseModel):
    """Request schema for batch predictions."""

    properties: List[PredictionRequest] = Field(..., min_length=1, max_length=100)


class PredictionResponse(BaseModel):
    """Response schema for a single prediction."""

    predicted_price: float
    currency: str = "USD"
    input_features: Dict[str, Any]
    confidence_note: str = "Prediction based on trained ML model."


class BatchPredictionResponse(BaseModel):
    """Response schema for batch predictions."""

    predictions: List[PredictionResponse]
    count: int


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    model_loaded: bool
    version: str = "0.1.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown events."""
    # Startup: load model
    global _model
    try:
        model_path = Path(os.getenv("MODEL_PATH", str(MODEL_PATH)))
        _model = load_model(model_path)
        logger.info("Model loaded successfully from %s", model_path)
    except FileNotFoundError:
        logger.warning(
            "No trained model found at %s. Run training before predictions.",
            MODEL_PATH,
        )
    yield
    # Shutdown
    logger.info("Shutting down API")


app = FastAPI(
    title="Real Estate Price Predictor API",
    description="Predict real estate prices based on property features using machine learning.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Handle unexpected exceptions globally."""
    logger.error("Unhandled exception: %s", exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "message": str(exc)},
    )


@app.get("/", response_model=Dict[str, str])
def root() -> Dict[str, str]:
    """Root endpoint with API info."""
    return {
        "message": "Real Estate Price Predictor API",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
    }


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if _model is not None else "degraded",
        model_loaded=_model is not None,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict_single(request: PredictionRequest) -> PredictionResponse:
    """Predict price for a single property.

    Args:
        request: Property features.

    Returns:
        Prediction response with estimated price.

    Raises:
        HTTPException: If model is not loaded or prediction fails.
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train model first.")

    try:
        input_dict = request.model_dump()
        prediction = predict(_model, input_dict)
        predicted_price = round(float(prediction[0]), 2)

        return PredictionResponse(
            predicted_price=predicted_price,
            input_features=input_dict,
        )
    except ValueError as e:
        logger.error("Prediction validation error: %s", e)
        raise HTTPException(status_code=422, detail=f"Validation error: {str(e)}")
    except Exception as e:
        logger.error("Prediction error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """Predict prices for multiple properties.

    Args:
        request: Batch of property features.

    Returns:
        Batch prediction response.
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train model first.")

    try:
        input_list = [prop.model_dump() for prop in request.properties]
        predictions = predict(_model, input_list)

        responses = []
        for prop, pred in zip(request.properties, predictions):
            responses.append(PredictionResponse(
                predicted_price=round(float(pred), 2),
                input_features=prop.model_dump(),
            ))

        return BatchPredictionResponse(predictions=responses, count=len(responses))
    except Exception as e:
        logger.error("Batch prediction error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


def run_server() -> None:
    """Run the FastAPI server with uvicorn."""
    import uvicorn
    uvicorn.run(
        "src.api:app",
        host=API_HOST,
        port=API_PORT,
        reload=API_DEBUG,
        log_level="info",
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run_server()
