import random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection   import train_test_split, StratifiedKFold
from sklearn.preprocessing     import StandardScaler
from sklearn.metrics           import accuracy_score, mean_absolute_error
from sklearn.neighbors         import NearestNeighbors
from keras.callbacks           import EarlyStopping
import json

# ─────────────────────────────────────────────────────────────────────────────
# GPU setup (optional)
# ─────────────────────────────────────────────────────────────────────────────
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    try:
        # only GPU #7 visible
        tf.config.set_visible_devices([gpus[7]], "GPU")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print("GPU config error:", e)


def main():
    # ------------------------------------------------------------------
    # Load models
    # ------------------------------------------------------------------
    model_clf = keras.models.load_model(
        "models_and_outputs/adamw_columns_n_k_k2_kmin_kmax_knn_Ci_TPi.keras",
        compile=False                 # comparing classification
    )
    model_reg = keras.models.load_model(
        "models_and_outputs_regression/regression_columns_n_k_k2_kmin_kmax_knn_Ci_TPi.keras",
        compile=False                 # with regression
    )

    # ------------------------------------------------------------------
    # Load scalers
    # ------------------------------------------------------------------
    scaler_clf = StandardScaler()
    with open('models_and_outputs/adamw_columns_n_k_k2_kmin_kmax_knn_Ci_TPi.scaler.json') as f:
        d = json.load(f)
    scaler_clf.mean_ = d['mean']
    scaler_clf.scale_ = d['scale']

    scaler_reg = StandardScaler()
    with open('models_and_outputs_regression/regression_columns_n_k_k2_kmin_kmax_knn_Ci_TPi.scaler.json') as f:
        d = json.load(f)
    scaler_reg.mean_ = d['mean']
    scaler_reg.scale_ = d['scale']

    # ------------------------------------------------------------------
    # Load feature order
    # ------------------------------------------------------------------
    with open('models_and_outputs/adamw_columns_n_k_k2_kmin_kmax_knn_Ci_TPi.features.json') as f:
        d = json.load(f)
    FEATURES_clf = d['features']

    with open('models_and_outputs_regression/regression_columns_n_k_k2_kmin_kmax_knn_Ci_TPi.features.json') as f:
        d = json.load(f)
    FEATURES_reg = d['features']

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    df = pd.read_csv("../data/data_for_training_new_04_04_25.csv")

    gamma = df['gamma']
    beta = df['beta']
    dim = df['dim']
    y_true = dim

    X_train_clf = df[FEATURES_clf].to_numpy(dtype=float)
    X_train_clf = scaler_clf.transform(X_train_clf)
    proba = model_clf.predict(X_train_clf)
    y_pred_clf = proba.argmax(axis=1) + 1
    print(np.mean(y_pred_clf == y_true))
    results = pd.DataFrame({'gamma': gamma, 'beta': beta, 'dim': dim, 'y_pred': y_pred_clf})
    # Save classified training data to print confusion matrices
    results.to_csv("classified_train_data.csv", index=False)

    X_train_reg = df[FEATURES_reg].to_numpy(dtype=float)
    X_train_reg = scaler_reg.transform(X_train_reg)
    y_reg = model_reg.predict(X_train_reg).flatten()
    y_reg_round = np.round(y_reg).astype(np.int64)
    print(np.mean(y_reg_round == y_true))

    results = pd.DataFrame({'gamma': gamma, 'beta': beta, 'dim': dim, 'y_pred_round': y_reg_round, 'y_pred': y_reg})
    # Save classified training data with the regressor to print confusion matrices
    results.to_csv("classified_train_data_regression.csv", index=False)


    # ------------------------------------------------------------------
    # Load real world data
    # ------------------------------------------------------------------
    #df = pd.read_csv("../data/real_nets_properties__14_06_25_predictions.csv")
    #df = pd.read_csv("../data/real_nets_properties__01_04_25.csv")
    df = pd.read_csv("../data/real_networks_filtered_final.csv")

    X_clf  = df[FEATURES_clf].to_numpy(dtype=float)
    X_clf = scaler_clf.transform(X_clf)
    proba = model_clf.predict(X_clf)   # shape (n_samples, n_classes)
    y_pred_clf = proba.argmax(axis=1)             # 0-based class indices
    y_pred_clf = y_pred_clf + 1

    X_reg  = df[FEATURES_reg].to_numpy(dtype=float)
    X_reg = scaler_reg.transform(X_reg)
    y_reg = model_reg.predict(X_reg).flatten()
    y_reg_round = np.round(y_reg).astype(np.int64)

    results = pd.DataFrame({'name': df['network_name'], 'y_pred_clf': y_pred_clf, 'y_reg': y_reg, 'y_reg_round': y_reg_round})
    # Save predicted results on real world data (with clf and regressor)
    # Agreement metrics can be recomputed if necessary
    results.to_csv("real_nets_prediction_filtered.csv", index=False)

    # ------------------------------------------------------------------
    # Compute agreement metrics
    # ------------------------------------------------------------------
    diff_signed = (y_reg_round - y_pred_clf).astype(np.int64)
    diff_abs = np.abs(diff_signed).astype(np.int64)
    equal_mask = (y_reg_round == y_pred_clf)

    n_total = int(diff_abs.size)
    n_equal = int(np.sum(equal_mask))
    n_diff  = int(n_total - n_equal)

    # Overall agreement
    agreement_fraction_equal = float(n_equal / n_total) if n_total > 0 else np.nan
    agreement_percent_equal = float(100.0 * agreement_fraction_equal) if n_total > 0 else np.nan
    print("Percentage agreement:", agreement_percent_equal)

    # Discrepancy-only stats
    if n_diff > 0:
        disc = diff_abs[~equal_mask].astype(np.int64)
        discrepancy_mean_abs_diff   = float(np.mean(disc))
        discrepancy_median_abs_diff = float(np.median(disc))
        discrepancy_min_abs_diff    = int(np.min(disc))
        discrepancy_max_abs_diff    = int(np.max(disc))
        q1, q3 = np.percentile(disc, [25, 75])
        discrepancy_q1_abs_diff     = float(q1)
        discrepancy_q3_abs_diff     = float(q3)
        discrepancy_std_abs_diff    = float(np.std(disc))
        discrepancy_max_count       = int(np.sum(disc == discrepancy_max_abs_diff))

        print("Median discrepancy:", discrepancy_median_abs_diff)
        print("Mean discrepancy:", discrepancy_mean_abs_diff)
        print("Q1 discrepancy:", discrepancy_q1_abs_diff)
        print("Q3 discrepancy", discrepancy_q3_abs_diff)
        print("STD discrepancy:", discrepancy_std_abs_diff)
        print("Maximum discrepancy:", discrepancy_max_abs_diff)


main()