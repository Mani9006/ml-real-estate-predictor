"""Setup configuration for Real Estate Price Predictor."""

from setuptools import setup, find_packages

setup(
    name="real-estate-price-predictor",
    version="0.1.0",
    description="A machine learning project for predicting real estate prices",
    author="Mani",
    author_email="myfamily9006@gmail.com",
    python_requires=">=3.9",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "joblib>=1.3.0",
        "fastapi>=0.100.0",
        "uvicorn>=0.23.0",
        "pydantic>=2.0.0",
    ],
    extras_require={
        "test": ["pytest>=7.4.0", "pytest-cov>=4.1.0", "httpx>=0.24.0"],
        "notebook": ["jupyter>=1.0.0", "matplotlib>=3.7.0", "seaborn>=0.12.0"],
        "dev": ["black>=23.0.0", "flake8>=6.0.0", "mypy>=1.5.0"],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
)
