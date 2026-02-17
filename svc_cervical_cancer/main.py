# assignment1_30281042.py
# DATA 622 / MDCH 615 — Winter 2026
# Assignment 1: SVM (sklearn.svm.SVC) on Cervical Cancer Risk Factors dataset (UCI)

import sys
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    balanced_accuracy_score,
)

DATA_FILE = "risk_factors_cervical_cancer.csv"
RANDOM_STATE = 42


def main() -> None:
    # Load dataset 
    try:
        df = pd.read_csv(DATA_FILE, na_values=["?"])
    except FileNotFoundError:
        print(f"ERROR: '{DATA_FILE}' not found. Put it in the same folder as this script.")
        sys.exit(1)

    # Target variable
    target = "Biopsy"

    # Continuous features only (excluding all bool/binary indicators)
    features = [
        "Age",
        "Number of sexual partners",
        "First sexual intercourse",
        "Num of pregnancies",
        "Smokes (years)",
        "Smokes (packs/year)",
        "Hormonal Contraceptives (years)",
        "IUD (years)",
        "STDs (number)",
        "STDs: Number of diagnosis",
        "STDs: Time since first diagnosis",
        "STDs: Time since last diagnosis",
    ]

    # Extract X, y variables
    X = df[features].copy()
    y = df[target].copy()

    # Ensure numeric data types
    for col in features:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    y = pd.to_numeric(y, errors="coerce")

    if y.isna().any():
        raise ValueError("Target 'Biopsy' contains missing/non-numeric values after conversion.")

    # Train/test split with shuffling
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        shuffle=True,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Preprocessing 
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)

    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_test_scaled = scaler.transform(X_test_imp)

    # Hyperparameter tuning: choose kernel by mean F1 from 5-fold CV on training data
    kernels = ["linear", "poly", "rbf", "sigmoid"]
    best_kernel = None
    best_mean_f1 = float("-inf")

    for k in kernels:
        svm = SVC(kernel=k, class_weight="balanced")
        scores = cross_val_score(svm, X_train_scaled, y_train, cv=5, scoring="f1")
        mean_f1 = scores.mean()
        print(f"Kernel={k:7s} | CV mean F1 = {mean_f1:.4f}")

        if mean_f1 > best_mean_f1:
            best_mean_f1 = mean_f1
            best_kernel = k

    # Final training on full training data
    final_model = SVC(kernel=best_kernel, class_weight="balanced")
    final_model.fit(X_train_scaled, y_train)

    # Final evaluation on test data
    y_pred = final_model.predict(X_test_scaled)
    y_score = final_model.decision_function(X_test_scaled)  # for AUC

    f1 = f1_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_score)
    bal_acc = balanced_accuracy_score(y_test, y_pred)

    print("\n=== Final Test Evaluation ===")
    print("Chosen kernel:", best_kernel)
    print(f"F1 score: {f1:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"AUC: {auc:.4f}")
    print(f"Balanced accuracy: {bal_acc:.4f}")


if __name__ == "__main__":
    main()
