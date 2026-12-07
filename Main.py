import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pandas.api.types import is_numeric_dtype, is_string_dtype
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# =========================
# LOAD DATA
# =========================

dataP = pd.read_csv(r"C:\ara\S8\Aprenti auto\SA\train.csv")

print("\nCOLUMNS:", dataP.columns.tolist())
print("DTYPES:\n", dataP.dtypes)

# =========================
# AUTO-DETECT TARGET COLUMN
# =========================

TARGET = dataP.select_dtypes(include="number").columns[-1]
print("\nTARGET COLUMN DETECTED:", TARGET)

EXCLUDED_COLUMNS = {"study_hours", "class_attendance", "sleep_hours"}

# =========================
# BASIC FUNCTIONS
# =========================

def calculate_average_score(data, target):
    return data[target].mean()

def check_null_values(data):
    return data.isnull().sum()

def duplicate_rows(data):
    return data[data.duplicated(keep=False)]

# =========================
# STATISTICS PER UNIQUE VALUE
# =========================

def calculate_unique_means(data, target):
    results = {}
    for column in data.columns:
        if column == target or column in EXCLUDED_COLUMNS:
            continue
        if data[column].dtype == "object" or data[column].nunique() < 10:
            means = {}
            for value in data[column].dropna().unique():
                means[value] = data.loc[data[column] == value, target].mean()
            results[column] = means
    return results

def calculate_std_dev_of_means(data, target):
    std_devs = {}
    for column in data.columns:
        if column == target or column in EXCLUDED_COLUMNS:
            continue
        if data[column].dtype == "object" or data[column].nunique() < 10:
            means = [
                data.loc[data[column] == value, target].mean()
                for value in data[column].dropna().unique()
            ]
            std_devs[column] = pd.Series(means).std()
    return std_devs

def calculate_median_scores(data, target):
    medians = {}
    for column in data.columns:
        if column == target or column in EXCLUDED_COLUMNS:
            continue
        if data[column].dtype == "object" or data[column].nunique() < 10:
            median_dict = {}
            for value in data[column].dropna().unique():
                median_dict[value] = data.loc[data[column] == value, target].median()
            medians[column] = median_dict
    return medians

# =========================
# VARIANCE OF MEANS (NUMERIC)
# =========================

def calculate_variance_of_means(data, target):
    variances = {}
    for column in data.columns:
        if column == target or column in EXCLUDED_COLUMNS:
            continue
        if data[column].dtype != "object" and data[column].nunique() >= 10:
            bins = pd.qcut(data[column], q=10, duplicates='drop')
            means = [
                data.loc[bins == b, target].mean()
                for b in bins.unique()
                if not data.loc[bins == b, target].empty
            ]
            if len(means) > 1:
                variances[column] = pd.Series(means).var()
    return variances

def should_remove_numeric_columns(data, target, threshold=0.5):
    variances = calculate_variance_of_means(data, target)
    to_remove = [col for col, var in variances.items() if var < threshold]
    return to_remove

def should_remove_columns(data, target, threshold=1.0):
    std_devs = calculate_std_dev_of_means(data, target)
    to_remove = [col for col, std in std_devs.items() if std < threshold]
    return to_remove

# =========================
# PREPROCESSING
# =========================

def fill_missing_values(data, target):
    data = data.copy()
    for col in data.columns:
        if col == target:
            continue
        if is_string_dtype(data[col]):
            data[col] = data[col].fillna(data[col].mode()[0])
        elif is_numeric_dtype(data[col]):
            data[col] = data[col].fillna(data[col].median())
    return data

def standardize_numeric_columns(data, target):
    data = data.copy()
    numeric_cols = data.select_dtypes(include=["int64", "float64"]).columns
    for col in numeric_cols:
        if col != target:
            std = data[col].std()
            if std != 0:
                data[col] = (data[col] - data[col].mean()) / std
    return data

def clip_outliers(data, target):
    data = data.copy()
    for col in data.select_dtypes(include=["int64", "float64"]).columns:
        if col == target:
            continue
        lower = data[col].quantile(0.01)
        upper = data[col].quantile(0.99)
        data[col] = data[col].clip(lower, upper)
    return data

def encode_categorical_columns(data, target):
    data = data.copy()
    categorical_cols = [
        col for col in data.columns
        if col != target and is_string_dtype(data[col])
    ]
    return pd.get_dummies(data, columns=categorical_cols, drop_first=True)

def preprocess_for_model(data, target):
    data = fill_missing_values(data, target)
    data = clip_outliers(data, target)
    data = standardize_numeric_columns(data, target)
    data = encode_categorical_columns(data, target)
    return data

# =========================
# REDUCTION DES COLONNES INUTILES
# =========================

def remove_low_variance_columns(data, target,
                                cat_threshold=1.0,
                                num_threshold=0.5):
    data = data.copy()
    
    # Prétraitement minimal pour calcul de variance
    data_clean = fill_missing_values(data, target)
    data_clean = clip_outliers(data_clean, target)
    data_clean = standardize_numeric_columns(data_clean, target)
    
    # Colonnes à supprimer
    cols_to_remove_cat = should_remove_columns(data_clean, target, cat_threshold)
    cols_to_remove_num = should_remove_numeric_columns(data_clean, target, num_threshold)
    
    # Sécurité : ne jamais supprimer les colonnes ID ou la variable cible
    id_cols = [col for col in cols_to_remove_num if col.startswith("ID")]
    cols_to_remove_num = [col for col in cols_to_remove_num if col not in id_cols]
    
    cols_to_remove = set(cols_to_remove_cat + cols_to_remove_num)
    cols_to_remove.discard(target)  # ✅ safe for set
    
    # Supprime les colonnes sélectionnées
    data.drop(columns=cols_to_remove, inplace=True)
    return data

# =========================
# EDA VISUALIZATION
# =========================

def Plot_means_vs_target(data, target):
    means_dict = calculate_unique_means(data, target)
    for column, means in means_dict.items():
        plt.figure(figsize=(9, 5))
        plt.bar(means.keys(), means.values(), alpha=0.7)
        plt.ylim(0, 100)
        plt.title(f"Mean {target} per unique value of {column}")
        plt.xlabel(column)
        plt.ylabel(f"Mean {target}")
        plt.tight_layout()
        plt.show()

# =========================
# SVM VISUALIZATION
# =========================

def visualize_svm_results(y_true, y_pred):
    # Sous-échantillonnage pour la lisibilité du graphique (max 800 points)
    # On entraîne sur tous les points mais on n'en affiche que 800 pour éviter un graphique saturé
    if len(y_true) > 800:
        idx = np.random.choice(len(y_true), 800, replace=False)
        y_true = y_true.iloc[idx] if hasattr(y_true, 'iloc') else y_true[idx]
        y_pred = y_pred[idx]

    errors = y_true - y_pred
    plt.figure(figsize=(18, 5))

    # True vs Predicted
    plt.subplot(1, 3, 1)
    plt.scatter(y_true, y_pred, alpha=0.6)
    plt.plot([0, 100], [0, 100], "r--")
    plt.xlabel("True Grades")
    plt.ylabel("Predicted Grades")
    plt.title("True vs Predicted Grades")

    # Residuals
    plt.subplot(1, 3, 2)
    plt.scatter(y_pred, errors, alpha=0.6)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Predicted Grades")
    plt.ylabel("Residuals")
    plt.title("Residuals vs Predictions")

    # Error distribution
    plt.subplot(1, 3, 3)
    plt.hist(errors, bins=20, alpha=0.7)
    plt.axvline(0, linestyle="--")
    plt.xlabel("Prediction Error")
    plt.ylabel("Count")
    plt.title("Error Distribution")

    plt.tight_layout()
    plt.show()

# =========================
# SVM TRAIN/TEST WITH SEPARATE DATA
# =========================

def train_and_test_svm(data, target, test_size=0.3, kernel="rbf", C=10, gamma="scale", epsilon=0.1, degree=3, sample_size=1000, visualize=True):
    if sample_size is not None and sample_size < len(data):
        data = data.sample(sample_size, random_state=42)

    processed_data = preprocess_for_model(data, target)
    X = processed_data.drop(columns=[target])
    y = processed_data[target]

    # Train/test split to ensure different values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

    # Train SVM
    model = SVR(kernel=kernel, C=C, gamma=gamma, epsilon=epsilon, degree=degree)
    model.fit(X_train, y_train)

    # Predict on unseen test data
    y_pred = model.predict(X_test)

    # Metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\n===== SVM REGRESSION TEST RESULTS =====")
    print(f"Kernel = {kernel}")
    print(f"Degree = {degree}")
    print(f"C = {C}, gamma = {gamma}, epsilon = {epsilon}")
    print(f"MAE  : {mae:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"R²   : {r2:.3f}")

    if visualize:
        visualize_svm_results(y_test, y_pred)

    return {"model": model, "MAE": mae, "RMSE": rmse, "R²": r2}

# =========================
# HYPERPARAMETER SEARCH
# =========================

def test_best_settings(data, target):
    best_MAE = float("inf")
    best_RMSE = float("inf")
    best_R2 = 0
    best_model_info = None

    for kernel in ["rbf", "linear", "poly", "sigmoid"]:
        # Only vary degree for polynomial kernel; keep it fixed otherwise
        degrees = [0, 1, 2, 3, 4] if kernel == "poly" else [3]

        # Only vary gamma for rbf, poly and sigmoid; keep it fixed otherwise
        gammas = ["scale", "auto"] if kernel in ["rbf", "poly", "sigmoid"] else ["scale"]

        for degree in degrees:
            for C in range(10, 200, 10):
                for gamma in gammas:
                    for epsilon in [0.01, 0.5, 0.01]:
                        result = train_and_test_svm(
                            data,
                            target,
                            test_size=0.3,
                            kernel=kernel,
                            C=C,
                            gamma=gamma,
                            epsilon=epsilon,
                            degree=degree,
                            sample_size=800,
                            visualize=False,
                        )
                        if (result["RMSE"] < best_RMSE):
                            best_MAE = result["MAE"]
                            best_RMSE = result["RMSE"]
                            best_R2 = result["R²"]
                            best_model_info = {
                                "kernel": kernel,
                                "degree": degree,
                                "C": C,
                                "gamma": gamma,
                                "epsilon": epsilon,
                                "MAE": best_MAE,
                                "RMSE": best_RMSE,
                                "R²": best_R2
                            }

    print("\n===== BEST SVM SETTINGS =====")
    print(best_model_info)
    return best_model_info


# =========================
# EXPORT GÉNÉRIQUE (Tous algorithmes)
# =========================

def export_predictions(model, data_train, target, test_file_path, output_filename="predictions.csv"):
    """
    Fonction générique de génération de prédictions sur le fichier test inconnu.
    Accepte n'importe quel modèle déjà entraîné (SVR, Arbre, Forêt...).
    """
    print(f"\n[INFO] Génération des prédictions finales sur {test_file_path}...")
    
    if not os.path.exists(test_file_path):
        print(f"[ERREUR] Le fichier {test_file_path} est introuvable.")
        return

    data_test = pd.read_csv(test_file_path)
    test_ids = data_test['id']
    
    processed_train = preprocess_for_model(data_train, target)
    X_train_cols = processed_train.drop(columns=[target]).columns
    
    data_test_temp = data_test.copy()
    data_test_temp[target] = 0
    processed_test = preprocess_for_model(data_test_temp, target)
    X_final_test = processed_test.drop(columns=[target])
    X_final_test = X_final_test.reindex(columns=X_train_cols, fill_value=0)
    
    final_preds = model.predict(X_final_test)
    
    submission = pd.DataFrame({'id': test_ids, 'exam_score': final_preds})
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, output_filename)
    submission.to_csv(output_path, index=False)
    print(f"[SUCCÈS] Prédictions enregistrées dans : {output_path}")
    print(f"Aperçu :\n{submission.head()}")


# =========================
# MAIN
# =========================

def main():
    print("\nAverage target score:")
    print(calculate_average_score(dataP, TARGET))

    print("\nNull values per column:")
    print(check_null_values(dataP))

    print("\nDuplicate rows:")
    print(duplicate_rows(dataP))

    print("\nColumns to consider removing due to low variance (categorical):")
    print(should_remove_columns(dataP, TARGET, threshold=1.0))

    print("\nNumeric columns to consider removing due to low variance:")
    print(should_remove_numeric_columns(dataP, TARGET, threshold=0.5))

    print("\nRemoving low variance columns...")
    dataP_clean = remove_low_variance_columns(dataP, TARGET,
                                              cat_threshold=1.0,
                                              num_threshold=0.5)
    print("Remaining columns:", dataP_clean.columns.tolist())

    # Meilleurs paramètres trouvés par test_best_settings() :
    # kernel=linear, C=160, epsilon=0.5 → RMSE=8.27, R²=0.77
    # Pour relancer la recherche complète, décommentez la ligne ci-dessous :
    # best_settings = test_best_settings(dataP_clean, TARGET)
    best_settings = {
        "kernel": "linear",
        "C": 160,
        "epsilon": 0.5,
        "gamma": "scale",
        "degree": 3
    }
    svm_result = train_and_test_svm(dataP_clean, TARGET, kernel=best_settings["kernel"], C=best_settings["C"], gamma=best_settings["gamma"], epsilon=best_settings["epsilon"], degree=best_settings["degree"], sample_size=10000)

    # ÉTAPE FINALE : PRÉDICTION SUR LE FICHIER TEST.CSV
    TEST_FILE = r"C:\ara\S8\Aprenti auto\SA\test.csv"
    export_predictions(
        svm_result["model"],
        dataP_clean,
        TARGET,
        TEST_FILE,
        output_filename="predictions_svr.csv"
    )

    #train_and_test_svm(dataP_clean, TARGET, kernel="linear", C=10, gamma="scale", epsilon=0.01, degree=3, sample_size=800)

if __name__ == "__main__":
    main()