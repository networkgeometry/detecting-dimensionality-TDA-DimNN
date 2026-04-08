"""
Trains a *plain* MLP (no skip connections) 5× for every feature subset.
Keeps only the best run per subset, saved in both .keras (with metadata)
  and .h5 formats.
Writes a CSV with per-run metrics (accuracy, time, epochs, feature set).
"""

import os, time, json, pathlib, random, argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler
from keras.callbacks import EarlyStopping

# ---------------------------------------------------------------------------
# GPU visibility
# ---------------------------------------------------------------------------
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    try:
        # expose only GPU-0 (or change indices as you wish)
        tf.config.set_visible_devices([gpus[0]], "GPU")
        for gpu in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)
        logical = tf.config.list_logical_devices("GPU")
        print(f"{len(gpus)} physical GPUs, {len(logical)} logical visible.")
    except RuntimeError as e:
        print("GPU config error:", e)

# ---------------------------------------------------------------------------
# SEEDS
# ---------------------------------------------------------------------------
def set_global_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    # Setting the seeds is not enough for full determinism
    # But usually full determinism is not needed
    # Specially if we are running the experiment 4 times and reporting mean +- std
    # Forcing determinism makes the experiment 1.5 - 3 times slower
    # tf.config.experimental.enable_op_determinism()

# ---------------------------------------------------------------------------
# Plain-MLP builder 
# ---------------------------------------------------------------------------
def build_plain_mlp(
    input_dim: int,
    hidden_layer_sizes,
    output_dim: int,
    dropout_rate: float = 0.0,
    activation: str = "relu",
    final_activation: str = "softmax",
) -> keras.Model:
    """
    Parameters
    ----------
    input_dim : int
        Number of input features.
    hidden_layer_sizes : list[int]
        Width of each hidden Dense layer.
    output_dim : int
        Number of classes (units in the output Dense layer).
    dropout_rate : float
        Dropout applied *after* each Dense layer (0.0 = off).
    """
    x_in = keras.Input(shape=(input_dim,), name="features")
    x = x_in
    for i, width in enumerate(hidden_layer_sizes):
        x = keras.layers.Dense(width, activation=activation, name=f"dense_{i}")(x)
        if dropout_rate > 0.0:
            x = keras.layers.Dropout(dropout_rate, name=f"drop_{i}")(x)
    out = keras.layers.Dense(output_dim, activation=final_activation, name="logits")(x)
    return keras.Model(x_in, out, name="plain_mlp")

def main():
    # ---------------------------------------------------------------------------
    # Feature subsets and their short names
    # ---------------------------------------------------------------------------
    FEATURE_SETS = [
        ["Ct", "Cs", "Cp", "tp1_t", "tp1_s", "tp1_p"],
        ["num_nodes", "Ct", "Cs", "Cp", "tp1_t", "tp1_s", "tp1_p"],
        ["num_nodes", "avg_degree", "Ct", "Cs", "Cp", "tp1_t", "tp1_s", "tp1_p"],
        ["num_nodes", "avg_degree", "normalized_second_moment",
        "Ct", "Cs", "Cp", "tp1_t", "tp1_s", "tp1_p"],
        ["num_nodes", "avg_degree", "normalized_second_moment", "min_k", "max_k",
        "Ct", "Cs", "Cp", "tp1_t", "tp1_s", "tp1_p"],
        ["num_nodes", "avg_degree", "normalized_second_moment", "min_k", "max_k",
        "avg_knn", "Ct", "Cs", "Cp", "tp1_t", "tp1_s", "tp1_p"],
        # ---------------------------------------------------------------
        ["tp1_t", "tp1_s", "tp1_p"],
        ["num_nodes", "tp1_t", "tp1_s", "tp1_p"],
        ["num_nodes", "avg_degree", "tp1_t", "tp1_s", "tp1_p"],
        ["num_nodes", "avg_degree", "normalized_second_moment",
        "tp1_t", "tp1_s", "tp1_p"],
        ["num_nodes", "avg_degree", "normalized_second_moment", "min_k", "max_k",
        "tp1_t", "tp1_s", "tp1_p"],
        ["num_nodes", "avg_degree", "normalized_second_moment", "min_k", "max_k",
        "avg_knn", "tp1_t", "tp1_s", "tp1_p"],
        # ---------------------------------------------------------------
        ["Ct", "Cs", "Cp"],
        ["num_nodes", "Ct", "Cs", "Cp"],
        ["num_nodes", "avg_degree", "Ct", "Cs", "Cp"],
        ["num_nodes", "avg_degree", "normalized_second_moment", "Ct", "Cs", "Cp"],
        ["num_nodes", "avg_degree", "normalized_second_moment", "min_k", "max_k",
        "Ct", "Cs", "Cp"],
        ["num_nodes", "avg_degree", "normalized_second_moment", "min_k", "max_k",
        "avg_knn", "Ct", "Cs", "Cp"],
    ]

    SET_NAMES = [
        "Ci_TPi", "n_Ci_TPi", "n_k_Ci_TPi", "n_k_k2_Ci_TPi",
        "n_k_k2_kmin_kmax_Ci_TPi", "n_k_k2_kmin_kmax_knn_Ci_TPi",
        "TPi", "n_TPi", "n_k_TPi", "n_k_k2_TPi",
        "n_k_k2_kmin_kmax_TPi", "n_k_k2_kmin_kmax_knn_TPi",
        "Ci", "n_Ci", "n_k_Ci", "n_k_k2_Ci",
        "n_k_k2_kmin_kmax_Ci", "n_k_k2_kmin_kmax_knn_Ci",
    ]
    assert len(FEATURE_SETS) == len(SET_NAMES)

    # ---------------------------------------------------------------------------
    # PATHS
    # ---------------------------------------------------------------------------
    OUT_DIR = pathlib.Path("models_and_outputs_MLP")
    OUT_DIR.mkdir(exist_ok=True)
    CSV_PATH = OUT_DIR / "results_MLP_5runs.csv"
    MODEL_TEMPLATE = "MLP_columns_{name}"

    # ---------------------------------------------------------------------------
    # DATA
    # ---------------------------------------------------------------------------
    DATA   = pd.read_csv("../data/data_for_training_new_04_04_25.csv")
    LABELS = DATA["dim"] - 1
    NUM_CLASSES = LABELS.nunique()

    # ---------------------------------------------------------------------------
    # RECORDS
    # ---------------------------------------------------------------------------
    records = []

    # ---------------------------------------------------------------------------
    # TRAINING LOOP
    # ---------------------------------------------------------------------------
    HIDDEN = [
        32, 64, 64, 128, 256, 512, 1024, 1024, 512,
        256, 128, 64, 64, 64, 32, 32, 16, 16, 16, 8, 8,
    ]

    for feat_cols, short_name in zip(FEATURE_SETS, SET_NAMES):
        print(f"\n=== Feature set: {short_name} ({len(feat_cols)} cols) ===")

        X_raw = DATA[feat_cols].to_numpy(dtype=np.float32)
        scaler = StandardScaler().fit(X_raw)
        X_all  = scaler.transform(X_raw)

        best_val_acc = -np.inf
        best_model   = None
        best_seed    = None

        for run_idx in range(5):
            seed = 42 + run_idx
            set_global_seed(seed)

            model = build_plain_mlp(
                input_dim=len(feat_cols),
                hidden_layer_sizes=HIDDEN,
                output_dim=NUM_CLASSES,
                dropout_rate=0.0,
            )
            model.compile(
                optimizer=keras.optimizers.AdamW(learning_rate=5e-4),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )

            cb = EarlyStopping(patience=10, monitor="val_loss",
                            restore_best_weights=True, verbose=0)

            tic  = time.monotonic()
            hist = model.fit(
                X_all, LABELS,
                validation_split=0.2,
                epochs=200,
                batch_size=64,
                callbacks=[cb],
                verbose=2,
            )
            toc = time.monotonic()

            train_acc = hist.history["accuracy"][-1]
            val_acc   = hist.history["val_accuracy"][-1]
            n_epochs  = len(hist.history["loss"])

            print(f"  run {run_idx+1}/5 | "
                f"train_acc={train_acc:.3f}  val_acc={val_acc:.3f}  "
                f"epochs={n_epochs}  time={toc-tic:.1f}s")

            records.append({
                "feature_set": short_name,
                "run": run_idx + 1,
                "train_acc": train_acc,
                "val_acc": val_acc,
                "epochs": n_epochs,
                "time_sec": toc - tic,
            })

            if val_acc > best_val_acc:
                best_val_acc, best_model, best_seed = val_acc, model, seed

        # save the single best model
        keras_path = OUT_DIR / f"{MODEL_TEMPLATE.format(name=short_name)}.keras"
        h5_path    = OUT_DIR / f"{MODEL_TEMPLATE.format(name=short_name)}.h5"

        best_model.save(keras_path, include_optimizer=False)
        best_model.save(h5_path, include_optimizer=False, save_format="h5")

        with open(keras_path.with_suffix(".scaler.json"), "w") as f:
            json.dump({"mean": scaler.mean_.tolist(),
                    "scale": scaler.scale_.tolist(),
                    "features": feat_cols}, f)
            
        # ---- write features next to the model ------------------------
        with open(keras_path.with_suffix(".features.json"), "w") as f:
            json.dump({"features": feat_cols}, f)

        print(f" → best val_acc={best_val_acc:.3f} (seed={best_seed}) — saved.")

    # ---------------------------------------------------------------------------
    # Write CSV
    # ---------------------------------------------------------------------------
    pd.DataFrame.from_records(records).to_csv(CSV_PATH, index=False)
    print("Results written to", CSV_PATH)

if __name__ == "__main__":
    main()