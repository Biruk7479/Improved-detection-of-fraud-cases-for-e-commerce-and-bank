# Notebooks

This directory contains all Jupyter notebooks for the fraud detection project.

## Notebooks Overview

### 1. eda-fraud-data.ipynb
**Purpose**: Exploratory Data Analysis for E-commerce Fraud Data

**Contents**:
- Data loading and initial inspection
- Data cleaning and handling duplicates
- Univariate and bivariate analysis
- Class distribution analysis
- Temporal, device, and IP analysis
- Key findings and insights

**Expected Runtime**: ~5-10 minutes

**Output**: `../data/processed/fraud_data_cleaned.csv`

---

### 2. eda-creditcard.ipynb
**Purpose**: Exploratory Data Analysis for Credit Card Transaction Data

**Contents**:
- Data loading and inspection
- Statistical analysis of PCA features (V1-V28)
- Time and Amount feature analysis
- Correlation analysis
- Outlier detection
- Temporal pattern identification

**Expected Runtime**: ~5-10 minutes

**Output**: `../data/processed/creditcard_cleaned.csv`

---

### 3. feature-engineering.ipynb
**Purpose**: Feature Engineering and Data Preprocessing

**Contents**:
- IP address to country mapping (geolocation)
- Temporal feature creation
- Behavioral feature engineering
- Feature encoding (One-Hot Encoding)
- Feature scaling (StandardScaler)
- Class imbalance handling (SMOTE)

**Expected Runtime**: ~10-15 minutes (IP mapping is intensive)

**Outputs**:
- `../data/processed/fraud_data_processed.csv`
- `../data/processed/fraud_data_resampled.csv`
- `../data/processed/creditcard_processed.csv`
- `../data/processed/creditcard_resampled.csv`

---

### 4. modeling.ipynb
**Purpose**: Model Building, Training, and Evaluation

**Contents**:
- Train-test split (stratified)
- Baseline model: Logistic Regression
- Ensemble models: Random Forest, XGBoost
- Model evaluation (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC)
- Cross-validation (Stratified K-Fold)
- Model comparison and selection
- Model persistence

**Expected Runtime**: ~20-30 minutes

**Outputs**:
- All trained models saved to `../models/`
- Performance comparison CSVs

---

### 5. shap-explainability.ipynb (Task 3 - Final Submission)
**Purpose**: Model Interpretation and Explainability

**Contents** (To be completed):
- SHAP value calculation
- Feature importance visualization
- Individual prediction explanation
- Business insights and recommendations

**Expected Runtime**: ~15-20 minutes

---

## Execution Order

⚠️ **Important**: Run notebooks in the following sequence:

1. `eda-fraud-data.ipynb`
2. `eda-creditcard.ipynb`
3. `feature-engineering.ipynb`
4. `modeling.ipynb`
5. `shap-explainability.ipynb`

## Prerequisites

Ensure you have:
- Installed all requirements: `pip install -r ../requirements.txt`
- Downloaded datasets to `../data/raw/`
- Sufficient disk space (~2GB for processed data)

## Tips

- **Clear outputs** before committing to reduce repository size
- Use **cell execution numbers** to track workflow
- **Save checkpoints** after long-running cells
- **Document insights** in markdown cells as you discover them

## Troubleshooting

### Memory Issues
If you encounter memory errors:
- Close other applications
- Restart Jupyter kernel
- Process data in smaller chunks

### Long Runtime
IP mapping in `feature-engineering.ipynb` can be slow:
- Expected: 5-10 minutes for 150k records
- Use progress bars (tqdm) to monitor
- Consider saving intermediate results

### Import Errors
```python
# If modules not found:
import sys
sys.path.append('..')
```

## Contact

For notebook-specific questions, refer to:
- Inline code comments
- Markdown explanations
- README.md in project root
