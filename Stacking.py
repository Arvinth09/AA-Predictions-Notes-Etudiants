import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -------------------------
# File paths and sample size
# -------------------------
TRAIN_FILE = r"C:\Users\matte\Desktop\TER\train.csv"
TEST_FILE  = r"C:\Users\matte\Desktop\TER\test.csv"
OUTPUT_FILE = os.path.join(os.path.dirname(TRAIN_FILE), "sample_submission.csv")
SAMPLE_SIZE = 20000  # Use a bigger sample if memory allows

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
# Preprocessing functions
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
    cat_cols = [col for col in data.columns if col != target and data[col].dtype=="object"]
    return pd.get_dummies(data, columns=cat_cols, drop_first=True)

def preprocess_for_model(data, target):
    data = fill_missing_values(data, target)
    data = standardize_numeric_columns(data, target)
    data = encode_categorical_columns(data, target)
    return data

def preprocess_for_poly(data, numeric_cols):
    poly = PolynomialFeatures(degree=2, include_bias=False)
    poly_feats = poly.fit_transform(data[numeric_cols])
    poly_cols = poly.get_feature_names_out(numeric_cols)
    non_numeric = data.drop(columns=numeric_cols).to_numpy()
    combined = np.hstack([poly_feats, non_numeric])
    all_cols = list(poly_cols) + list(data.drop(columns=numeric_cols).columns)
    return combined, all_cols

# -------------------------
# Visualization function
# -------------------------
def visualize_results(y_true, y_pred):
    errors = y_true - y_pred
    plt.figure(figsize=(18,5))

    # True vs Predicted
    plt.subplot(1,3,1)
    plt.scatter(y_true, y_pred, alpha=0.5)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    plt.xlabel("True values")
    plt.ylabel("Predicted values")
    plt.title("True vs Predicted")

    # Residuals vs Predicted
    plt.subplot(1,3,2)
    plt.scatter(y_pred, errors, alpha=0.5)
    plt.axhline(0, color='r', linestyle='--', lw=2)
    plt.xlabel("Predicted values")
    plt.ylabel("Residuals")
    plt.title("Residuals vs Predicted")

    # Error distribution
    plt.subplot(1,3,3)
    plt.hist(errors, bins=30, edgecolor='k')
    plt.xlabel("Error (y_true - y_pred)")
    plt.ylabel("Count")
    plt.title("Error distribution")

    plt.tight_layout()
    plt.show()

# -------------------------
# Stacking training
# -------------------------
def train_stacking(data, target):
    processed = preprocess_for_model(data, target)
    X = processed.drop(columns=[target])
    y = processed[target]

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    # --------- Base models ---------
    print("\nTraining SVM...")
    svm = SVR(kernel="rbf", C=10, gamma="auto", epsilon=0.5)
    svm.fit(X_train, y_train)
    print("SVM settings:", svm.get_params())

    print("\nTraining Polynomial Regression...")
    numeric_cols = X_train.select_dtypes(include=["float64","int64"]).columns
    X_train_poly, poly_features = preprocess_for_poly(X_train, numeric_cols)
    poly_model = LinearRegression()
    poly_model.fit(X_train_poly, y_train)
    print("Polynomial Regression settings:", poly_model.get_params())

    print("\nTraining Decision Tree...")
    tree = DecisionTreeRegressor(max_depth=8, min_samples_leaf=5, random_state=42)
    tree.fit(X_train, y_train)
    print("Decision Tree settings:", tree.get_params())

    print("\nTraining Random Forest...")
    rf = RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_leaf=5,
                               random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    print("Random Forest settings:", rf.get_params())

    # --------- Validation stacking ---------
    X_val_poly, _ = preprocess_for_poly(X_val, numeric_cols)
    stack_val = np.column_stack([
        svm.predict(X_val),
        poly_model.predict(X_val_poly),
        tree.predict(X_val),
        rf.predict(X_val)
    ])

    meta = LinearRegression()
    meta.fit(stack_val, y_val)
    print("\nMeta Linear Regression settings:", meta.get_params())

    # --------- Metrics ---------
    final_pred = meta.predict(stack_val)
    mae = mean_absolute_error(y_val, final_pred)
    rmse = np.sqrt(mean_squared_error(y_val, final_pred))
    r2 = r2_score(y_val, final_pred)

    print("\n===== STACKING RESULTS =====")
    print("MAE :", round(mae,2))
    print("RMSE:", round(rmse,2))
    print("R2  :", round(r2,3))

    # --------- Visualisation ---------
    visualize_results(y_val, final_pred)

    return svm, poly_model, tree, rf, meta, numeric_cols, X.columns

# -------------------------
# Export predictions
# -------------------------
def export_predictions(models):
    svm, poly_model, tree, rf, meta, numeric_cols, feature_cols = models
    data_test = pd.read_csv(TEST_FILE)
    ids = data_test["id"]

    data_test[TARGET] = 0
    processed_test = preprocess_for_model(data_test, TARGET)
    X_test = processed_test.drop(columns=[TARGET])
    X_test = X_test.reindex(columns=feature_cols, fill_value=0)

    X_test_poly, _ = preprocess_for_poly(X_test, numeric_cols)

    stack_test = np.column_stack([
        svm.predict(X_test),
        poly_model.predict(X_test_poly),
        tree.predict(X_test),
        rf.predict(X_test)
    ])
    final_pred = meta.predict(stack_test)

    submission = pd.DataFrame({"id": ids, "exam_score": final_pred})
    submission.to_csv(OUTPUT_FILE, index=False)
    print("\nPredictions saved to:", OUTPUT_FILE)
    print(submission.head())

# -------------------------
# Main
# -------------------------
def main():
    models = train_stacking(dataP, TARGET)
    export_predictions(models)

if __name__ == "__main__":
    main()
