import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -------------------------
# File paths and sample size
# -------------------------
TRAIN_FILE = r"C:\Users\matte\Desktop\TER\train.csv"
TEST_FILE  = r"C:\Users\matte\Desktop\TER\test.csv"
OUTPUT_FILE = os.path.join(os.path.dirname(TRAIN_FILE), "sample_submission.csv")
SAMPLE_SIZE = 10000

# -------------------------
# Load data
# -------------------------
dataP = pd.read_csv(TRAIN_FILE)

print("Original dataset size:", len(dataP))

if len(dataP) > SAMPLE_SIZE:
    dataP = dataP.sample(SAMPLE_SIZE, random_state=42)
    print("Sampled dataset to:", SAMPLE_SIZE)

TARGET = dataP.select_dtypes(include="number").columns[-1]
print("Target column:", TARGET)

# -------------------------
# Preprocessing
# -------------------------
def fill_missing_values(data, target):
    data = data.copy()

    for col in data.columns:
        if col == target:
            continue

        if data[col].dtype == "object":
            data[col] = data[col].fillna(data[col].mode()[0])
        else:
            data[col] = data[col].fillna(data[col].median())

    return data


def standardize_numeric_columns(data, target):
    data = data.copy()

    numeric_cols = data.select_dtypes(include=["int64","float64"]).columns

    for col in numeric_cols:
        if col != target:
            std = data[col].std()
            if std != 0:
                data[col] = (data[col]-data[col].mean())/std

    return data


def encode_categorical_columns(data, target):
    data = data.copy()

    cat_cols = [col for col in data.columns if col != target and data[col].dtype == "object"]

    return pd.get_dummies(data, columns=cat_cols, drop_first=True)


def preprocess_for_model(data, target):
    data = fill_missing_values(data, target)
    data = standardize_numeric_columns(data, target)
    data = encode_categorical_columns(data, target)

    return data

# -------------------------
# Hyperparameter search
# -------------------------
def find_best_hyperparameters(X_train, y_train):

    pipeline = Pipeline([
        ("poly", PolynomialFeatures()),
        ("model", LinearRegression())
    ])

    param_grid = {
        "poly__degree": [1, 2, 3],
        "poly__include_bias": [False],
        "model__fit_intercept": [True, False]
    }

    grid = GridSearchCV(
        pipeline,
        param_grid,
        cv=5,
        scoring="neg_mean_squared_error",
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    print("\nBest hyperparameters:", grid.best_params_)

    return grid.best_estimator_

# -------------------------
# Training
# -------------------------
def train_polynomial_regression(data, target):

    processed = preprocess_for_model(data, target)

    X = processed.drop(columns=[target])
    y = processed[target]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Searching best hyperparameters...")

    model = find_best_hyperparameters(X_train, y_train)

    print("Training final Polynomial Regression model...")
    model.fit(X_train, y_train)

    pred = model.predict(X_val)

    mae = mean_absolute_error(y_val, pred)
    rmse = np.sqrt(mean_squared_error(y_val, pred))
    r2 = r2_score(y_val, pred)

    print("\n===== POLYNOMIAL REGRESSION RESULTS =====")
    print("MAE :", round(mae,2))
    print("RMSE:", round(rmse,2))
    print("R2  :", round(r2,3))

    return model, X.columns

# -------------------------
# Export predictions
# -------------------------
def export_predictions(model, feature_cols):

    data_test = pd.read_csv(TEST_FILE)

    ids = data_test["id"]

    data_test[TARGET] = 0

    processed_test = preprocess_for_model(data_test, TARGET)

    X_test = processed_test.drop(columns=[TARGET])

    X_test = X_test.reindex(columns=feature_cols, fill_value=0)

    predictions = model.predict(X_test)

    submission = pd.DataFrame({
        "id": ids,
        "exam_score": predictions
    })

    submission.to_csv(OUTPUT_FILE, index=False)

    print("\nPredictions saved to:", OUTPUT_FILE)
    print(submission.head())

# -------------------------
# Main
# -------------------------
def main():

    model, feature_cols = train_polynomial_regression(dataP, TARGET)

    export_predictions(model, feature_cols)


if __name__ == "__main__":
    main()
