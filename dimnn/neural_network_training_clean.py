"""
Trains a residual MLP 5× for every feature subset.
Keeps only the best run per subset, saved in both .keras (with metadata)
  and .h5 formats.
Writes a CSV with per-run metrics (accuracy, time, epochs, feature set).
"""

import os, time, json, pathlib, random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler
from keras.callbacks import EarlyStopping
from residual_network import build_residual_mlp

gpus = tf.config.list_physical_devices('GPU')
if gpus:
  # Restrict TensorFlow to only use the first GPU
  try:
    tf.config.set_visible_devices(gpus[7], 'GPU')
    logical_gpus = tf.config.list_logical_devices('GPU')
    print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPU")
  except RuntimeError as e:
    # Visible devices must be set before GPUs have been initialized
    print(e)

def write_checkpoint(records, csv_path):
    """Append-or-create the CSV every time a subset finishes."""
    df = pd.DataFrame.from_records(records)
    # If the file already exists we drop it in one shot; this avoids
    # header-management headaches and keeps the code tiny.
    df.to_csv(csv_path, index=False)


# ---------------------------------------------------------------------------
# SEEDS
# ---------------------------------------------------------------------------
def set_global_seed(seed: int = 0) -> None:
    """Reset Python, NumPy and TF seeds for repeatability."""
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    # Setting the seeds is not enough for full determinism
    # But usually full determinism is not needed
    # Specially if we are running the experiment 4 times and reporting mean +- std
    # Forcing determinism makes the experiment 1.5 - 3 times slower
    # tf.config.experimental.enable_op_determinism()

def main():
    print("STARTING")
    # ---------------------------------------------------------------------------
    # Feature subsets and their short names
    # ---------------------------------------------------------------------------
    FEATURE_SETS = [
       ["num_nodes", "avg_degree", "normalized_second_moment", "min_k", "max_k",
        "avg_knn", "Ct", "Cs", "Cp", "tp1_t", "tp1_s", "tp1_p"],
        ["num_nodes", "avg_degree", "normalized_second_moment", "min_k", "max_k",
        "Ct", "Cs", "Cp", "tp1_t", "tp1_s", "tp1_p"],
        ["num_nodes", "avg_degree", "normalized_second_moment",
        "Ct", "Cs", "Cp", "tp1_t", "tp1_s", "tp1_p"],
        ["num_nodes", "avg_degree", "Ct", "Cs", "Cp", "tp1_t", "tp1_s", "tp1_p"],
        ["num_nodes", "Ct", "Cs", "Cp", "tp1_t", "tp1_s", "tp1_p"],
        ["Ct", "Cs", "Cp", "tp1_t", "tp1_s", "tp1_p"],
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
        "n_k_k2_kmin_kmax_knn_Ci_TPi", "n_k_k2_kmin_kmax_Ci_TPi",
        "n_k_k2_Ci_TPi", "n_k_Ci_TPi", "n_Ci_TPi", "Ci_TPi",
        "TPi", "n_TPi", "n_k_TPi", "n_k_k2_TPi",
        "n_k_k2_kmin_kmax_TPi", "n_k_k2_kmin_kmax_knn_TPi",
        "Ci", "n_Ci", "n_k_Ci", "n_k_k2_Ci",
        "n_k_k2_kmin_kmax_Ci", "n_k_k2_kmin_kmax_knn_Ci",
    ]

    assert len(FEATURE_SETS) == len(SET_NAMES), "feature list / name mismatch"

    # ---------------------------------------------------------------------------
    # PATHS
    # ---------------------------------------------------------------------------
    OUT_DIR = pathlib.Path("models_and_outputs")
    OUT_DIR.mkdir(exist_ok=True)

    CSV_PATH = OUT_DIR / "results_adamw_5times.csv"
    MODEL_TEMPLATE = "adamw_columns_{name}"

    # ---------------------------------------------------------------------------
    # DATA
    # ---------------------------------------------------------------------------
    DATA = pd.read_csv("../data/data_for_training_new_04_04_25.csv")
    LABELS = DATA["dim"] - 1              # ensure zero-indexed
    NUM_CLASSES = LABELS.nunique()

    # ---------------------------------------------------------------------------
    # RECORDS
    # ---------------------------------------------------------------------------
    # ─── If we already have a CSV, load it so we don't duplicate rows ────
    if CSV_PATH.exists() and CSV_PATH.stat().st_size:
        records = pd.read_csv(CSV_PATH).to_dict("records")
        print(f"Loaded {len(records)} existing records from previous run.")
    else:
        records = []

    # ---------------------------------------------------------------------------
    # TRAINING LOOP
    # ---------------------------------------------------------------------------
    print("Starting loop")
    for feat_cols, short_name in zip(FEATURE_SETS, SET_NAMES):
        if any(r["feature_set"] == short_name for r in records):
            print(f"Skipping {short_name} – results already in CSV.")
            continue

        print(f"\n=== Feature set: {short_name} ({len(feat_cols)} cols) ===")

        # prep feature matrix once per subset
        X_raw = DATA[feat_cols].to_numpy(dtype=np.float32)
        scaler = StandardScaler().fit(X_raw)
        X_all = scaler.transform(X_raw)

        best_val_acc = -np.inf
        best_model   = None
        best_seed    = None

        # five independent runs
        for run_idx in range(5):
            seed = 42 + run_idx
            set_global_seed(seed)

            model = build_residual_mlp(
                input_dim=len(feat_cols),
                hidden_layer_sizes=[
                    32, 64, 64, 128, 256, 512, 1024, 1024, 512,
                    256, 128, 64, 64, 64, 32, 32, 16, 16, 16, 8, 8
                ],
                output_dim=NUM_CLASSES,
                dropout_rate=0.5,
            )

            model.compile(
                optimizer=keras.optimizers.AdamW(learning_rate=5e-4),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )

            cb = EarlyStopping(monitor="val_loss", patience=10,
                            restore_best_weights=True, verbose=0)
            

            tic = time.monotonic()
            hist = model.fit(X_all, LABELS, validation_split=0.2, epochs=200,
                batch_size=64, callbacks=[cb],verbose=2)
            toc = time.monotonic()

            train_acc = hist.history["accuracy"][-1]
            val_acc   = hist.history["val_accuracy"][-1]
            n_epochs  = len(hist.history["loss"])

            print(f"  run {run_idx+1}/5 | "
                f"train_acc={train_acc:.3f}  val_acc={val_acc:.3f}  "
                f"epochs={n_epochs}  time={toc-tic:.1f}s")

            # add to results table
            records.append({
                "feature_set": short_name,
                "run": run_idx + 1,
                "train_acc": train_acc,
                "val_acc": val_acc,
                "epochs": n_epochs,
                "time_sec": toc - tic,
            })

            # keep best
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model   = model
                best_seed    = seed

        # ----------------------------------------------------------------------
        # save the SINGLE best model for this feature subset
        # ----------------------------------------------------------------------
        print(f" → best val_acc={best_val_acc:.3f} (seed={best_seed}) — saving")
        meta = {"features": feat_cols}

        keras_path = OUT_DIR / f"{MODEL_TEMPLATE.format(name=short_name)}.keras"
        h5_path    = OUT_DIR / f"{MODEL_TEMPLATE.format(name=short_name)}.h5"

        best_model.save(keras_path, include_optimizer=False)
        best_model.save(h5_path, include_optimizer=False, save_format="h5")

        # also keep JSON of the scaler
        with open(keras_path.with_suffix(".scaler.json"), "w") as f:
            json.dump({"mean": scaler.mean_.tolist(),
                    "scale": scaler.scale_.tolist(),
                    "features": feat_cols}, f)
        
        # ---- write features next to the model ------------------------
        with open(keras_path.with_suffix(".features.json"), "w") as f:
            json.dump({"features": feat_cols}, f)

        write_checkpoint(records, CSV_PATH)

    # ---------------------------------------------------------------------------
    # 6 ─ write the results CSV
    # ---------------------------------------------------------------------------
    write_checkpoint(records, CSV_PATH)
    print("\nResults written to", CSV_PATH)


if __name__ == "__main__":
    main()
    print("Training completed.")