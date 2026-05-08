# Architecture Documentation

## Real Estate Price Predictor - System Architecture

### Overview

The Real Estate Price Predictor is a Python-based machine learning application that estimates property prices based on various features. The system follows a modular pipeline architecture separating concerns into data generation, feature engineering, model training, and serving layers.

```
+------------------+     +-------------------+     +----------------+
|  Data Generator  | --> | Feature Engineer  | --> | Model Trainer  |
|  (synthetic data)|     | (transformations) |     | (GB/RF regress)|
+------------------+     +-------------------+     +--------+-------+
                                                             |
                                                    +--------v-------+
                                                    | Model Artifact |
                                                    |  (joblib file) |
                                                    +--------+-------+
                                                             |
                                                    +--------v-------+
                                                    |   FastAPI      |
                                                    |   Server       |
                                                    +----------------+
```

### Module Descriptions

#### 1. Data Generator (`src/data_generator.py`)
- Generates synthetic but statistically realistic real estate data
- Uses a physics-inspired pricing formula based on real-world correlations
- Supports configurable sample counts and random seeds
- Outputs CSV files for downstream consumption
- Includes data validation functions

**Key Components:**
- `generate_real_estate_data()`: Main data generation function
- `validate_data()`: Data quality validation
- Pricing formula incorporating square footage, location, schools, crime, etc.

#### 2. Feature Engineering (`src/features.py`)
- Applies domain-specific transformations to raw data
- Creates interaction features and derived metrics
- Provides sklearn-compatible transformers for pipeline integration
- Supports log transforms, age calculation, and custom feature creation

**Key Components:**
- `PropertyAgeTransformer`: Converts year_built to property_age
- `InteractionFeaturesTransformer`: Creates interaction terms
- `LogTransformFeatures`: Applies log1p to skewed features
- `engineer_features()`: Main feature engineering orchestrator
- `build_model_pipeline()`: Constructs sklearn Pipeline

#### 3. Model Training (`src/model.py`)
- Implements the ML training pipeline
- Supports Gradient Boosting and Random Forest regressors
- Performs train/test splitting and cross-validation
- Computes comprehensive metrics (R2, RMSE, MAE, MAPE)
- Extracts and saves feature importance
- Handles model serialization with joblib

**Key Components:**
- `build_model_pipeline()`: Creates preprocessing + model pipeline
- `train_model()`: Full training workflow
- `calculate_metrics()`: Evaluation metrics computation
- `save_model()` / `load_model()`: Model persistence
- `predict()`: Inference wrapper

#### 4. API Server (`src/api.py`)
- FastAPI-based REST API for model serving
- Provides single and batch prediction endpoints
- Includes request validation with Pydantic schemas
- Health check endpoint for monitoring
- Proper error handling and logging

**Endpoints:**
- `GET /`: API information
- `GET /health`: Health status check
- `POST /predict`: Single property prediction
- `POST /predict/batch`: Batch prediction (up to 100)

#### 5. Configuration (`src/config.py`)
- Centralized configuration management
- Environment variable support
- Path definitions and model hyperparameters
- Logging configuration

### Data Flow

```
1. Data Generation
   Raw CSV (600 samples, 16 columns)
         |
         v
2. Feature Engineering
   Add: property_age, price_per_sqft, room_ratio,
        sqft_x_location, school_crime_index,
        total_rooms, garage_premium
         |
         v
3. Preprocessing Pipeline
   Categorical: OneHotEncoder
   Numerical: RobustScaler
         |
         v
4. Model Training
   GradientBoostingRegressor / RandomForestRegressor
   5-fold Cross-Validation
         |
         v
5. Model Artifact
   joblib file + metrics.json + feature_importance.csv
         |
         v
6. API Serving
   FastAPI with Pydantic validation
```

### Technology Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.9+ |
| ML Framework | scikit-learn |
| Web Framework | FastAPI |
| Data Processing | pandas, numpy |
| Serialization | joblib |
| Validation | pydantic |
| Testing | pytest |
| API Server | uvicorn |

### Design Decisions

1. **Sklearn Pipelines**: All preprocessing is encapsulated in sklearn Pipelines to prevent data leakage and ensure consistent transformations between training and inference.

2. **Modular Architecture**: Each module has a single responsibility, making the codebase maintainable and testable.

3. **Synthetic Data**: Using synthetic data ensures the project is immediately runnable without external data dependencies while maintaining realistic feature correlations.

4. **FastAPI over Flask**: FastAPI was chosen for automatic API documentation, native async support, and built-in request validation via Pydantic.

5. **Joblib over Pickle**: Joblib is more efficient for large numpy arrays commonly found in scikit-learn models.

6. **RobustScaler**: Chosen over StandardScaler to handle potential outliers in real estate data (luxury properties, distressed sales).

### Scalability Considerations

- The batch prediction endpoint supports up to 100 properties per request
- Model loading is done at startup (lifespan context) to avoid per-request overhead
- The `n_jobs=-1` parameter enables parallel tree construction during training

### Future Enhancements

- Hyperparameter tuning with Optuna or scikit-optimize
- Model monitoring and drift detection
- A/B testing framework for model variants
- Caching layer for frequent predictions
- Docker containerization for deployment
