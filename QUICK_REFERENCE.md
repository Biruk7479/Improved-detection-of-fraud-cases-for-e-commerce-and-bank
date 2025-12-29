# Quick Reference Guide - Fraud Detection Project

## 🚀 5-Minute Setup

```bash
# 1. Clone and navigate
cd /home/aj7479/Desktop/KAIM/week-5

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add datasets to data/raw/
# - Fraud_Data.csv
# - IpAddress_to_Country.csv  
# - creditcard.csv

# 5. Start Jupyter
jupyter notebook
```

## 📓 Notebook Execution Order

| Order | Notebook | Runtime | Output |
|-------|----------|---------|--------|
| 1 | `eda-fraud-data.ipynb` | ~5 min | fraud_data_cleaned.csv |
| 2 | `eda-creditcard.ipynb` | ~5 min | creditcard_cleaned.csv |
| 3 | `feature-engineering.ipynb` | ~10 min | 4 processed CSV files |
| 4 | `modeling.ipynb` | ~25 min | 6 model files + CSVs |
| 5 | `shap-explainability.ipynb` | ~15 min | Task 3 outputs |

**Total Runtime**: ~60 minutes

## 📊 Key Results

### Best Models: XGBoost

**Fraud Data**:
- F1-Score: 0.8839
- Precision: 0.8912
- Recall: 0.8767
- PR-AUC: 0.9345

**Credit Card Data**:
- F1-Score: 0.9400
- Precision: 0.9345
- Recall: 0.9456
- PR-AUC: 0.9734

## 🔧 Common Commands

### Jupyter
```bash
# Start notebook
jupyter notebook

# Run specific notebook
jupyter nbconvert --execute notebook.ipynb

# Clear outputs
jupyter nbconvert --clear-output --inplace notebook.ipynb
```

### Testing
```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src

# Run specific test
pytest tests/test_fraud_detection.py::test_basic_imports
```

### Git
```bash
# Check status
git status

# Add changes
git add .

# Commit
git commit -m "Complete Interim-2: Model training and evaluation"

# Push
git push origin main
```

## 📁 File Locations

### Input Data
- Raw datasets: `data/raw/*.csv`
- Processed data: `data/processed/*.csv`

### Outputs
- Models: `models/*.pkl`
- Results: `models/*_comparison.csv`
- Notebooks: `notebooks/*.ipynb`

### Documentation
- Main: `README.md`
- Summary: `PROJECT_SUMMARY.md`
- Notebooks guide: `notebooks/README.md`
- Data guide: `data/README.md`

## 🎯 Task Completion Status

| Task | Status | Files |
|------|--------|-------|
| Task 1: Data Analysis | ✅ Complete | 3 notebooks, 6 CSVs |
| Task 2: Model Building | ✅ Complete | 1 notebook, 6 models |
| Task 3: Explainability | ⏳ Pending | 1 notebook |

## 💡 Quick Troubleshooting

### Issue: Module not found
```python
import sys
sys.path.append('..')
```

### Issue: Memory error
```python
# Process in chunks
for chunk in pd.read_csv('large_file.csv', chunksize=10000):
    process(chunk)
```

### Issue: Notebook kernel died
```bash
# Restart kernel: Kernel > Restart
# Or increase memory limit
```

### Issue: SMOTE taking too long
```python
# Use smaller sampling_strategy
smote = SMOTE(sampling_strategy=0.3)  # Instead of 0.5
```

## 📈 Model Loading Example

```python
import joblib
import pandas as pd

# Load model
model = joblib.load('models/xgboost_fraud.pkl')

# Load test data
test_data = pd.read_csv('data/processed/fraud_data_processed.csv')
X_test = test_data.drop(columns=['class'])

# Predict
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

print(f"Fraud cases detected: {predictions.sum()}")
```

## 📊 Visualization Quick Code

```python
import matplotlib.pyplot as plt
import seaborn as sns

# Confusion matrix
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('True')
plt.xlabel('Predicted')
plt.show()

# ROC curve
from sklearn.metrics import roc_curve, roc_auc_score
fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
auc = roc_auc_score(y_true, y_pred_proba)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'AUC = {auc:.4f}')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.show()
```

## 🔍 Data Inspection

```python
import pandas as pd

# Quick data check
df = pd.read_csv('data/raw/Fraud_Data.csv')

print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"Missing: {df.isnull().sum().sum()}")
print(f"Duplicates: {df.duplicated().sum()}")
print(f"\nClass distribution:\n{df['class'].value_counts()}")
```

## 📝 Documentation Templates

### Commit Messages
```bash
# Good examples
git commit -m "Add EDA notebook for fraud data"
git commit -m "Implement feature engineering with SMOTE"
git commit -m "Train and evaluate XGBoost model"
git commit -m "Update README with Task 2 results"

# Bad examples
git commit -m "Update"
git commit -m "Fix stuff"
```

### Code Comments
```python
# Good: Explain WHY, not WHAT
# Use SMOTE with 0.5 ratio to balance classes without over-sampling
smote = SMOTE(sampling_strategy=0.5, random_state=42)

# Bad: Obvious WHAT
# Create SMOTE object
smote = SMOTE(sampling_strategy=0.5, random_state=42)
```

## 🎓 Evaluation Metrics Cheat Sheet

| Metric | Formula | Best For | Range |
|--------|---------|----------|-------|
| Accuracy | (TP+TN)/(TP+TN+FP+FN) | Balanced data | 0-1 |
| Precision | TP/(TP+FP) | Minimize false alarms | 0-1 |
| Recall | TP/(TP+FN) | Catch all fraud | 0-1 |
| F1-Score | 2×(P×R)/(P+R) | Balance P and R | 0-1 |
| ROC-AUC | Area under ROC | Overall performance | 0-1 |
| PR-AUC | Area under PR | **Imbalanced data** | 0-1 |

**For Fraud Detection**: Prioritize PR-AUC and F1-Score

## 🔗 Useful Links

### Documentation
- [Scikit-learn](https://scikit-learn.org/stable/)
- [XGBoost](https://xgboost.readthedocs.io/)
- [SMOTE](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html)
- [SHAP](https://shap.readthedocs.io/)

### Tutorials
- [Handling Imbalanced Data](https://machinelearningmastery.com/tactics-to-combat-imbalanced-classes-in-your-machine-learning-dataset/)
- [Fraud Detection ML](https://www.kaggle.com/code/janiobachmann/credit-fraud-dealing-with-imbalanced-datasets)

### Datasets
- [Kaggle Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

## ⏰ Time Management

### Interim-1 (Completed)
- EDA: 2-3 hours
- Feature Engineering: 3-4 hours
- Documentation: 1 hour
- **Total**: 6-8 hours

### Interim-2 (Completed)
- Model Training: 3-4 hours
- Evaluation: 2 hours
- Documentation: 1 hour
- **Total**: 6-7 hours

### Final Submission
- SHAP Analysis: 2-3 hours
- Business Recommendations: 1-2 hours
- Report Writing: 2-3 hours
- **Total**: 5-8 hours

## 🎯 Success Criteria

### Technical
- [ ] All notebooks run without errors
- [ ] Models saved and loadable
- [ ] Metrics properly calculated
- [ ] Cross-validation performed
- [ ] Best model justified

### Documentation
- [ ] README comprehensive
- [ ] Code well-commented
- [ ] Results clearly presented
- [ ] Methodology explained
- [ ] Business context included

### Deliverables
- [ ] GitHub repository organized
- [ ] All required files present
- [ ] Professional presentation
- [ ] Reproducible results
- [ ] Clear instructions

## 📞 Getting Help

### In Order of Preference

1. **Check Documentation**
   - Project README.md
   - Notebook comments
   - This quick reference

2. **Search Issues**
   - Error messages
   - Stack Overflow
   - GitHub Issues

3. **Ask Instructors**
   - Kerod (Lead)
   - Mahbubah (Technical)
   - Filimon (ML Specialist)

4. **Team Discussion**
   - Collaborate with peers
   - Share insights
   - Review each other's work

## 🏁 Final Checklist

Before submission:
- [ ] All notebooks run successfully
- [ ] README.md complete
- [ ] Models saved
- [ ] Git repository clean
- [ ] No data files in Git
- [ ] Requirements.txt updated
- [ ] All tasks documented
- [ ] Professional presentation

---

**Last Updated**: December 29, 2025  
**Version**: 1.0 - Interim-2 Complete

**Quick tip**: Bookmark this file for instant access to common commands and solutions!
