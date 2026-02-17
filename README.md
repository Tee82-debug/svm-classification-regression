# Support Vector Machines: Classification & Regression (scikit-learn)

This repository contains two applied machine learning projects demonstrating the use of **Support Vector Machines (SVMs)** for both **classification** and **regression** using **scikit-learn**.  
The projects emphasize correct preprocessing, cross-validation, and evaluation, following best practices to avoid data leakage.

---

## Project 1: SVM Classification – Cervical Cancer Risk Factors

### Objective
To train a **Support Vector Machine classifier (SVC)** to predict cervical cancer biopsy outcomes using clinical risk factor data.

### Dataset
- **Cervical Cancer Risk Factors Dataset** (UCI Machine Learning Repository)
- Target variable: `Biopsy` (binary)
- Only **continuous variables** were used, based on the official data dictionary.

### Methodology
- Model: `sklearn.svm.SVC`
- Train/Test split: **70% / 30%**, shuffled
- Class imbalance handled using `class_weight="balanced"`
- Preprocessing:
  - Median imputation for missing values
  - Standardization (zero mean, unit variance)
- Hyperparameter selection:
  - Kernels tested: `linear`, `poly`, `rbf`, `sigmoid`
  - Best kernel selected using **5-fold cross-validation** based on **mean F1 score**
- Final evaluation metrics (test set):
  - F1 score
  - Precision
  - Recall
  - AUC
  - Balanced accuracy

---

## Project 2: SVM Regression – Diabetes Dataset

### Objective
To train a **Support Vector Machine regressor (SVR)** to predict disease progression using physiological measurements.

### Dataset
- **Diabetes Dataset** from `sklearn.datasets`
- 10 baseline features
- Target: quantitative disease progression measure

### Methodology
- Model: `sklearn.svm.SVR`
- Train/Test split: **80% / 20%**, shuffled
- Preprocessing:
  - One-hot encoding of the `sex` feature (as instructed)
  - Standardization of all features
- Hyperparameter tuning:
  - Kernels tested: `linear`, `poly`, `rbf`, `sigmoid`
  - Polynomial degrees tested for `poly`: {1, 2, 3, 4, 5}
  - Best model selected using **5-fold cross-validation** based on **Mean Squared Error (MSE)**
- Final evaluation metrics (test set):
  - Mean Squared Error (MSE)
  - Mean Absolute Error (MAE)

---

## Requirements
- Python 3.x
- numpy
- pandas
- scikit-learn

Install dependencies:
```bash
pip install -r assignment1_svc_cervical_cancer/requirements.txt
pip install -r assignment2_svr_diabetes/requirements.txt
