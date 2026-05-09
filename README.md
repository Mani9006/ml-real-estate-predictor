# Real Estate Price Predictor

<p align="center">
  <img src="https://img.shields.io/badge/python-3.9%2B-blue.svg" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/sklearn-1.3%2B-orange.svg" alt="scikit-learn 1.3+">
  <img src="https://img.shields.io/badge/fastapi-0.100%2B-green.svg" alt="FastAPI 0.100+">
  <img src="https://img.shields.io/badge/build-passing-brightgreen.svg" alt="Build Passing">
  <img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT">
  <img src="https://img.shields.io/badge/code%20style-black-black.svg" alt="Code Style: Black">
</p>

Predicts residential property prices from a set of 15 numerical and categorical features. Trained on synthetically generated data with realistic distributions and correlations, served via FastAPI for single and batch predictions.

## Features

- Synthetic data generator with 16 property features and correlated pricing
- Feature engineering pipeline (property age, log transforms, interaction features)
- Gradient Boosting and Random Forest regression with 5-fold cross-validation
- FastAPI REST service with single and batch prediction endpoints
- Model persistence via joblib with metrics export
- 79 unit tests covering data generation, features, model, and API

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.9+ |
| ML Framework | scikit-learn |
| Web Framework | FastAPI |
| Data Processing | pandas, numpy |
| Validation | pydantic |
| Serialization | joblib |
| Testing | pytest, pytest-cov |
| Server | uvicorn |

## Architecture Overview

```
Data Generator (src/data_generator.py)
    |
    v
Feature Engineering (src/features.py)
    |-- PropertyAgeTransformer
    |-- LogTransformFeatures
    |-- InteractionFeaturesTransformer
    |
    v
Model Training (src/model.py)
    |-- GradientBoostingRegressor
    |-- RandomForestRegressor
    |-- Cross-validation (5-fold)
    |-- Metrics: R2, RMSE, MAE, MAPE
    |
    v
API Server (src/api.py)
    |-- GET /health
    |-- POST /predict (single)
    |-- POST /predict/batch (up to 100)
```

For a detailed architecture description, see [docs/architecture.md](docs/architecture.md).

## Setup Instructions

### Prerequisites

- Python 3.9 or higher
- pip or conda package manager

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd project_01_real_estate_predictor

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Or install as a package
pip install -e .
```

### Install with Optional Dependencies

```bash
# Install with testing tools
pip install -e ".[test]"

# Install with notebook support
pip install -e ".[notebook]"

# Install with all dev tools
pip install -e ".[dev]"
```

## Usage Examples

### 1. Generate Training Data

```bash
python -m src.data_generator
```

Or from Python:

```python
from src.data_generator import generate_real_estate_data

df = generate_real_estate_data(n_samples=600, random_state=42)
print(df.head())
```

### 2. Train the Model

```bash
python -m src.model
```

Or from Python:

```python
from src.model import train_model, save_model

pipeline, results = train_model(model_type="gradient_boosting")
print(f"Test R2: {results['test_metrics']['r2']:.4f}")
print(f"Test RMSE: ${results['test_metrics']['rmse']:,.2f}")

# Save artifacts
artifacts = save_model(pipeline, results)
```

### 3. Make Predictions

```python
from src.model import load_model, predict

pipeline = load_model()

# Single prediction
property_data = {
    "property_type": "Single Family",
    "city_tier": 2,
    "square_footage": 2200,
    "bedrooms": 4,
    "bathrooms": 2.5,
    "lot_size": 6000,
    "year_built": 2005,
    "garage_spaces": 2,
    "distance_to_center": 8.0,
    "location_score": 7.5,
    "school_rating": 8.0,
    "hoa_fees": 0,
    "condition": 4,
    "crime_rate": 3.0,
    "days_on_market": 10,
}

predicted_price = predict(pipeline, property_data)
print(f"Predicted Price: ${predicted_price[0]:,.2f}")
```

### 4. Run the API Server

```bash
python -m src.api
```

The server will start at `http://localhost:8000`.

#### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API information |
| `/health` | GET | Health check |
| `/predict` | POST | Single property prediction |
| `/predict/batch` | POST | Batch prediction (up to 100) |

#### API Usage Example

```bash
# Health check
curl http://localhost:8000/health

# Single prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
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
    "days_on_market": 15
  }'

# Batch prediction
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "properties": [
      { "property_type": "Single Family", "city_tier": 2, "square_footage": 2000, "bedrooms": 3, "bathrooms": 2.5, "lot_size": 5000, "year_built": 2005, "garage_spaces": 2, "distance_to_center": 10.0, "location_score": 7.5, "school_rating": 8.0, "hoa_fees": 0, "condition": 4, "crime_rate": 3.0, "days_on_market": 15 },
      { "property_type": "Condo", "city_tier": 1, "square_footage": 900, "bedrooms": 1, "bathrooms": 1.0, "lot_size": 0, "year_built": 2015, "garage_spaces": 1, "distance_to_center": 2.0, "location_score": 9.0, "school_rating": 9.0, "hoa_fees": 400, "condition": 5, "crime_rate": 2.0, "days_on_market": 5 }
    ]
  }'
```

### 5. API Documentation

When the server is running, interactive API documentation is available at:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Running Tests

```bash
# Run all tests
pytest

# Run with coverage report
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_model.py

# Run with verbose output
pytest -v
```

## Project Structure

```
project_01_real_estate_predictor/
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration constants
│   ├── data_generator.py      # Synthetic data generation
│   ├── features.py            # Feature engineering pipeline
│   ├── model.py               # ML model training
│   └── api.py                 # FastAPI prediction endpoint
├── tests/
│   ├── __init__.py
│   ├── test_data_generator.py
│   ├── test_features.py
│   ├── test_model.py
│   └── test_api.py
├── data/                      # Generated CSV datasets
├── models/                    # Trained model artifacts
├── notebooks/                 # Jupyter demos
├── docs/
│   └── architecture.md
├── requirements.txt
├── pyproject.toml
├── setup.py
├── README.md
├── LICENSE
└── .gitignore
```

## Feature Descriptions

The model uses the following features for price prediction:

| Feature | Description | Range |
|---------|-------------|-------|
| `property_type` | Single Family, Condo, Townhouse, Multi-Family | Categorical |
| `city_tier` | Metro, Urban, Suburban, Rural | 1-4 |
| `square_footage` | Interior living area | 400-8000 sqft |
| `bedrooms` | Number of bedrooms | 1-7 |
| `bathrooms` | Number of bathrooms | 1.0-6.0 |
| `lot_size` | Land area | 0-50,000 sqft |
| `year_built` | Construction year | 1880-2024 |
| `garage_spaces` | Garage parking spaces | 0-3 |
| `distance_to_center` | Miles from city center | 0.5-60 |
| `location_score` | Location quality | 1-10 |
| `school_rating` | School district rating | 1-10 |
| `hoa_fees` | Monthly HOA fees | $0-$1,200 |
| `condition` | Property condition | 1-5 |
| `crime_rate` | Crime index | 1-10 |
| `days_on_market` | Listing age in days | 0-300 |

## Roadmap

- [ ] **Hyperparameter Tuning**: Integrate Optuna or scikit-optimize for automated hyperparameter search
- [ ] **Docker Containerization**: Add Dockerfile and docker-compose for easy deployment
- [ ] **Model Monitoring**: Implement drift detection and performance monitoring
- [ ] **CI/CD Pipeline**: Add GitHub Actions for automated testing and deployment
- [ ] **Feature Store**: Centralize feature engineering for training/serving consistency
- [ ] **Explainability**: Add SHAP value explanations for individual predictions
- [ ] **Caching Layer**: Cache frequent predictions with Redis
- [ ] **A/B Testing**: Framework for comparing model variants in production
- [ ] **Database Integration**: Connect to PostgreSQL for persistent prediction logging
- [ ] **Web Frontend**: Simple React dashboard for interactive predictions

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'feat: add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

<p align="center">Built with Python, scikit-learn, and FastAPI</p>

---

<!-- showcase:start -->

## Research Report

**Hedonic Price Estimation for Residential Real Estate**

_An ensemble regression study on the Ames housing dataset with calibrated uncertainty intervals_

A self-contained research-grade report (Abstract, Introduction, Research Problem, Research Questions, Literature Review, Research Method, Data Description, Analysis, Discussion, Conclusion, Future Work, References) is published with this repository.

[Read the full report (PDF)](docs/research_report.pdf)

**Keywords:** real estate valuation, hedonic regression, gradient boosting, prediction intervals, FastAPI

![Research metrics](docs/research_metrics.png)

## Architecture

```mermaid
flowchart LR
    A[Synthetic Data Generator] --> B[Feature Engineering Pipeline]
    B --> B1[PropertyAge]
    B --> B2[LogTransform]
    B --> B3[InteractionFeatures]
    B --> C{Model}
    C --> C1[Gradient Boosting]
    C --> C2[Random Forest]
    C1 & C2 --> D[5-fold Cross-Validation]
    D --> E[Joblib Persistence]
    E --> F[FastAPI Service]
    F --> G[/predict/]
    F --> H[/predict/batch/]
```

## Test Results

![Test results](docs/test_results.png)

**79 passing**, **0 failing**, **0 skipped** (total 79, framework: pytest)

## References & Further Reading

- Friedman, J. H. (2001). *Greedy function approximation: A gradient boosting machine.* Annals of Statistics, 29(5), 1189-1232. [↗](https://projecteuclid.org/euclid.aos/1013203451)
- Breiman, L. (2001). *Random Forests.* Machine Learning, 45(1), 5-32. [↗](https://link.springer.com/article/10.1023/A:1010933404324)
- Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12, 2825-2830. [↗](https://jmlr.org/papers/v12/pedregosa11a.html)

## Author

**Manikanta Reddy Mandadhi** — Senior Data Scientist (RAG / Agentic AI)

GitHub: [@Mani9006](https://github.com/Mani9006/ml-real-estate-predictor) · LinkedIn: [reddy1999](https://www.linkedin.com/in/reddy1999) · Portfolio: [manikantabio.com](https://www.manikantabio.com)

<!-- showcase:end -->
