import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from sklearn.preprocessing import StandardScaler
import json

def main():
    # ------------------------------------------------------------------
    # Load training model
    # ------------------------------------------------------------------
    model = keras.models.load_model(
        "models_and_outputs/adamw_columns_n_k_k2_kmin_kmax_knn_Ci_TPi.keras",
        # "models_and_outputs/MLP_columns_n_k_k2_kmin_kmax_knn_Ci_TPi.keras",
        compile=False                 # we only need inference
    )

    # ------------------------------------------------------------------
    # Load scaler
    # ------------------------------------------------------------------
    scaler = StandardScaler()
    with open('models_and_outputs/adamw_columns_n_k_k2_kmin_kmax_knn_Ci_TPi.scaler.json') as f:
    # with open('models_and_outputs/MLP_columns_n_k_k2_kmin_kmax_knn_Ci_TPi.scaler.json') as f:
        d = json.load(f)
    scaler.mean_ = d['mean']
    scaler.scale_ = d['scale']

    # ------------------------------------------------------------------
    # Load feature order
    # ------------------------------------------------------------------
    with open('models_and_outputs/adamw_columns_n_k_k2_kmin_kmax_knn_Ci_TPi.features.json') as f:
    # with open('models_and_outputs/MLP_columns_n_k_k2_kmin_kmax_knn_Ci_TPi.features.json') as f:
        d = json.load(f)

    FEATURES = d['features']

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    # df = pd.read_csv("data_NN/data_for_training_new_04_04_25.csv")

    # gamma = df['gamma']
    # beta = df['beta']
    # dim = df['dim']

    # X_train = df[FEATURES].to_numpy(dtype=float)
    # X_train = scaler.transform(X_train)

    # proba = model.predict(X_train)
    # y_pred = proba.argmax(axis=1) + 1

    # results = pd.DataFrame({'gamma': gamma, 'beta': beta, 'dim': dim, 'y_pred': y_pred})
    # results.to_csv("classified_train_data.csv", index=False)



    df = pd.read_csv("real_nets_properties__01_04_25.csv")
    # df = pd.read_csv("real_nets_properties__14_06_25.csv")
    # df = pd.read_csv("real_nets_properties__with_temporal_16_06_25.csv")
    X  = df[FEATURES].to_numpy(dtype=float)

    X = scaler.transform(X)
    
    abs_z = np.abs(X)
    extreme_counts = (abs_z > 3).sum(axis=1)  # number of features with extreme values per sample

    df["OOD_flag"] = (extreme_counts > 0).astype(int)  # 1 = OOD, 0 = in-distribution
    df["n_extreme_features"] = extreme_counts

    proba = model.predict(X)   # shape (n_samples, n_classes)
    y_pred = proba.argmax(axis=1) 

    df["y_pred"] = y_pred + 1                  
    # for i in range(len(df)):
    #     print(df.iloc[i]['name'], "predicted dimension:", df.iloc[i]['y_pred'])
    #     print(proba[i])
    
    proba_cols = [f"dim{i+1}_prob" for i in range(10)]
    proba_df = pd.DataFrame(proba, columns=proba_cols)

    df = pd.concat([df.reset_index(drop=True), proba_df.reset_index(drop=True)], axis=1)
    # print(df.head())
    df.to_csv("real_nets_properties__01_04_25_predictions.csv", index=False)
    # df.to_csv("real_nets_properties__14_06_25_predictions.csv", index=False)
    # df.to_csv("real_nets_properties__with_temporal_16_06_25_predictions.csv", index=False)
    
main()
