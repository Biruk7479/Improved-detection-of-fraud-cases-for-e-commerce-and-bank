# Scripts

This directory contains utility scripts for the fraud detection project.

## Purpose

Scripts provide reusable functionality that can be:
- Imported into notebooks
- Run from command line
- Used in production pipelines

## Planned Scripts

### data_processing.py (Future)
```python
"""
Data loading and preprocessing utilities
"""
def load_fraud_data(path):
    # Load and validate fraud data
    pass

def clean_data(df):
    # Remove duplicates, handle missing values
    pass
```

### feature_engineering.py (Future)
```python
"""
Feature engineering functions
"""
def create_temporal_features(df):
    # Extract time-based features
    pass

def map_ip_to_country(ip_int, ip_country_df):
    # IP geolocation mapping
    pass
```

### model_utils.py (Future)
```python
"""
Model training and evaluation utilities
"""
def train_model(X, y, model_type='xgboost'):
    # Train specified model
    pass

def evaluate_model(y_true, y_pred, y_pred_proba):
    # Comprehensive evaluation
    pass
```

### predict.py (Future)
```python
"""
Prediction script for production
"""
import joblib

def predict_fraud(transaction_data):
    model = joblib.load('../models/xgboost_fraud.pkl')
    return model.predict(transaction_data)
```

## Usage

### From Notebooks
```python
import sys
sys.path.append('..')
from scripts.data_processing import load_fraud_data

df = load_fraud_data('../data/raw/Fraud_Data.csv')
```

### From Command Line
```bash
python scripts/predict.py --input data.csv --output predictions.csv
```

## Development Guidelines

When creating scripts:
1. **Modular**: One function, one purpose
2. **Documented**: Clear docstrings
3. **Tested**: Unit tests in `../tests/`
4. **Error Handling**: Graceful failures
5. **Logging**: Track execution progress

## Status

Currently, all logic is in notebooks. Scripts will be extracted for:
- **Production deployment**
- **Code reusability**
- **Automated pipelines**

This is planned for post-project improvements.
