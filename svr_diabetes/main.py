# assignment2_30281042.py
# DATA 622 / MDCH 615 — Winter 2026
# Assignment 2: SVR on sklearn Diabetes dataset

import numpy as np
import pandas as pd

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error

RANDOM_STATE = 42


def main() -> None:
    # Load Diabetes dataset (10 features + target)
    data = load_diabetes(as_frame=True)
    X = data.data.copy()
    y = data.target.copy()

    # One-hot encode sex (2nd column / 'sex')
    nominal_columns = ["sex"]
    enc = OneHotEncoder(categories="auto", sparse_output=False, handle_unknown="ignore")

    sex_enc = pd.DataFrame(
        enc.fit_transform(X[nominal_columns]),
        columns=enc.get_feature_names_out(nominal_columns),
        index=X.index
    )

    X_ohe = pd.concat([X.drop(columns=nominal_columns), sex_enc], axis=1)

    # 80/20 split, shuffled
    X_train, X_test, y_train, y_test = train_test_split(
        X_ohe, y,
        test_size=0.20,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Scale features (important for SVR)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Hyperparameter tuning:
    # Kernels: linear, poly, rbf, sigmoid
    # For poly: degree 1..5
    kernels = ["linear", "poly", "rbf", "sigmoid"]
    degrees = [1, 2, 3, 4, 5]

    best_kernel = None
    best_degree = None
    best_mse = np.inf  # minimize MSE

    for kernel in kernels:
        if kernel == "poly":
            for d in degrees:
                model = SVR(kernel="poly", degree=d)
                scores = cross_val_score(
                    model,
                    X_train_scaled,
                    y_train,
                    cv=5,
                    scoring="neg_mean_squared_error"
                )
                mse = -scores.mean()
                if mse < best_mse:
                    best_mse = mse
                    best_kernel = "poly"
                    best_degree = d
        else:
            model = SVR(kernel=kernel)
            scores = cross_val_score(
                model,
                X_train_scaled,
                y_train,
                cv=5,
                scoring="neg_mean_squared_error"
            )
            mse = -scores.mean()
            if mse < best_mse:
                best_mse = mse
                best_kernel = kernel
                best_degree = None

    # Train final model with best hyperparameters
    if best_kernel == "poly":
        final_model = SVR(kernel="poly", degree=best_degree)
    else:
        final_model = SVR(kernel=best_kernel)

    final_model.fit(X_train_scaled, y_train)

    # Evaluate on test set
    y_pred = final_model.predict(X_test_scaled)
    mse_test = mean_squared_error(y_test, y_pred)
    mae_test = mean_absolute_error(y_test, y_pred)

    # Print required outputs
    print("Chosen kernel:", best_kernel)
    print("Chosen degree:", best_degree)
    print(f"Test MSE: {mse_test:.4f}")
    print(f"Test MAE: {mae_test:.4f}")


if __name__ == "__main__":
    main()