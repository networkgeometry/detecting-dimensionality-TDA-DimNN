"""
Retrains regressors and classifiers ONLY to compute:
1) regressor pseudo-accuracy (after rounding)
2) agreement metrics between the rounded regressor output and classifier prediction
   on the SAME validation split (per-run):
   - mean absolute difference
   - percentage of agreement (fraction and percent)

MODELS ARE NOT SAVED USING THIS FILE
"""

import os, time, json, pathlib, random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler
from keras.callbacks import EarlyStopping

# Your residual builder
from residual_network import build_residual_mlp

# ---------------------------------------------------------------------------
# GPU setup 
# ---------------------------------------------------------------------------
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    try:
        tf.config.set_visible_devices([gpus[7]], "GPU")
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
    # tf.config.experimental.enable_op_determinism()  # intentionally off

# ---------------------------------------------------------------------------
# Plain MLP for regression
# ---------------------------------------------------------------------------
def build_plain_mlp(
    input_dim: int,
    hidden_layer_sizes,
    output_dim: int,
    dropout_rate: float = 0.0,
    activation: str = "relu",
    final_activation: str = "linear",
) -> keras.Model:
    x_in = keras.Input(shape=(input_dim,), name="features")
    x = x_in
    for i, width in enumerate(hidden_layer_sizes):
        x = keras.layers.Dense(width, activation=activation, name=f"dense_{i}")(x)
        if dropout_rate > 0.0:
            x = keras.layers.Dropout(dropout_rate, name=f"drop_{i}")(x)
    out = keras.layers.Dense(output_dim, activation=final_activation, name="logits")(x)
    return keras.Model(x_in, out, name="plain_mlp")

# ---------------------------------------------------------------------------
# Checkpoint writer: rewrite full CSV each time
# ---------------------------------------------------------------------------
def write_checkpoint(records, csv_path: pathlib.Path):
    df = pd.DataFrame.from_records(records)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

def main():
    # -----------------------------------------------------------------------
    # Feature subsets and names
    # -----------------------------------------------------------------------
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

    # -----------------------------------------------------------------------
    # Paths and output
    # -----------------------------------------------------------------------
    OUT_DIR = pathlib.Path("models_and_outputs_comparison")
    OUT_DIR.mkdir(exist_ok=True)
    CSV_PATH = OUT_DIR / "retrain_comparison_5runs_extra.csv"

    # -----------------------------------------------------------------------
    # Data
    # -----------------------------------------------------------------------
    DATA = pd.read_csv("../data/data_for_training_new_04_04_25.csv")
    # Regression target (float)
    Y_reg_master = DATA["dim"].astype(np.float32).to_numpy()
    # Classification labels: zero-indexed
    Y_clf_master = (DATA["dim"].astype(np.int64) - 1).to_numpy()
    NUM_CLASSES = int(DATA["dim"].nunique())

    # -----------------------------------------------------------------------
    # Training hyperparams
    # -----------------------------------------------------------------------
    HIDDEN = [
        32, 64, 64, 128, 256, 512, 1024, 1024, 512,
        256, 128, 64, 64, 64, 32, 32, 16, 16, 16, 8, 8,
    ]
    EPOCHS = 200
    BATCH_SIZE = 64
    PATIENCE = 10
    VAL_FRAC = 0.2  # Keras native split

    # -----------------------------------------------------------------------
    # Records (load if exists so we can resume)
    # -----------------------------------------------------------------------
    if CSV_PATH.exists() and CSV_PATH.stat().st_size:
        records = pd.read_csv(CSV_PATH).to_dict("records")
        print(f"Loaded {len(records)} existing records from previous run.")
    else:
        records = []

    # Helper to check if a (feature_set, run) is already recorded
    def already_done(fs, run_number):
        for r in records:
            if r.get("feature_set") == fs and int(r.get("run", -1)) == run_number:
                return True
        return False

    # -----------------------------------------------------------------------
    # Main loop: feature subset × 5 runs
    # -----------------------------------------------------------------------
    for feat_cols, short_name in zip(FEATURE_SETS, SET_NAMES):
        print(f"\n=== Feature set: {short_name} ({len(feat_cols)} cols) ===")

        # Standardize ON THE FULL DATA
        X_raw_master = DATA[feat_cols].to_numpy(dtype=np.float32)
        scaler = StandardScaler().fit(X_raw_master)
        X_all_master = scaler.transform(X_raw_master)

        n_samples = len(X_all_master)
        val_size = int(np.floor(VAL_FRAC * n_samples))

        for run_idx in range(5):
            run_number = run_idx + 1
            if already_done(short_name, run_number):
                print(f"Skipping {short_name} run {run_number} — already in CSV.")
                continue

            seed = 42 + run_idx
            set_global_seed(seed)

            # -----------------------------
            # PER-RUN PERMUTATION (key change)
            # We permute X and both targets with the run seed,
            # then rely on validation_split=0.2 to take the LAST 20% as val.
            # -----------------------------
            rng = np.random.default_rng(seed)
            perm = rng.permutation(n_samples)

            X_all = X_all_master[perm]
            Y_reg = Y_reg_master[perm]
            Y_clf = Y_clf_master[perm]

            # Pre-compute the validation slice for THIS run (last 20%)
            X_val_slice = X_all[-val_size:]
            y_reg_val_slice = Y_reg[-val_size:]
            y_clf_val_slice = Y_clf[-val_size:]

            # ============================
            # Regressor
            # ============================
            reg = build_plain_mlp(
                input_dim=X_all.shape[1],
                hidden_layer_sizes=HIDDEN,
                output_dim=1,
                dropout_rate=0.0,
                final_activation="linear",
            )
            reg.compile(
                optimizer=keras.optimizers.AdamW(learning_rate=5e-4),
                loss="mean_squared_error",
                metrics=[keras.metrics.MeanAbsoluteError()],
            )
            cb_reg = EarlyStopping(patience=PATIENCE, monitor="val_loss",
                                   restore_best_weights=True, verbose=0)

            tic = time.monotonic()
            # KERAS native split on the PERMUTED arrays
            hist_r = reg.fit(
                X_all, Y_reg,
                validation_split=VAL_FRAC,
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                callbacks=[cb_reg],
                verbose=2,
            )
            toc = time.monotonic()

            reg_val_loss = float(hist_r.history["val_loss"][-1])
            reg_val_mae  = float(hist_r.history["val_mean_absolute_error"][-1])
            reg_epochs   = len(hist_r.history["loss"])
            reg_time     = toc - tic

            # Predictions on this run's validation slice
            reg_preds = reg.predict(X_val_slice, verbose=0).flatten()
            reg_preds_round = np.round(reg_preds).astype(np.int64)
            y_val_round = np.round(y_reg_val_slice).astype(np.int64)

            # Pseudo-accuracy (rounded)
            reg_pseudo_acc = float(np.mean(reg_preds_round == y_val_round))

            # ============================
            # Classifier
            # ============================
            clf = build_residual_mlp(
                input_dim=X_all.shape[1],
                hidden_layer_sizes=HIDDEN,
                output_dim=NUM_CLASSES,
                dropout_rate=0.5,
            )
            clf.compile(
                optimizer=keras.optimizers.AdamW(learning_rate=5e-4),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )
            cb_clf = EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                   restore_best_weights=True, verbose=0)

            tic = time.monotonic()
            # KERAS native split on the same PERMUTED arrays
            hist_c = clf.fit(
                X_all, Y_clf,
                validation_split=VAL_FRAC,
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                callbacks=[cb_clf],
                verbose=2,
            )
            toc = time.monotonic()

            clf_train_acc = float(hist_c.history["accuracy"][-1])
            clf_val_acc   = float(hist_c.history["val_accuracy"][-1])
            clf_epochs    = len(hist_c.history["loss"])
            clf_time      = toc - tic

            # Classifier predictions on the same validation slice
            clf_probs = clf.predict(X_val_slice, verbose=0)
            clf_pred_idx = np.argmax(clf_probs, axis=1).astype(np.int64)
            clf_pred_label = clf_pred_idx + 1  # back to original label space

            # ============================
            # Agreement + discrepancy metrics (true-label partitions)
            # ============================
            true_label = (y_clf_val_slice + 1).astype(np.int64)  # ground truth in 1..NUM_CLASSES
            diff_signed = (reg_preds_round - clf_pred_label).astype(np.int64)
            diff_abs = np.abs(diff_signed).astype(np.int64)
            equal_mask = (reg_preds_round == clf_pred_label)

            n_total = int(diff_abs.size)
            n_equal = int(np.sum(equal_mask))
            n_diff  = int(n_total - n_equal)

            # Overall agreement
            agreement_mean_abs_diff = float(np.mean(diff_abs)) if n_total > 0 else np.nan
            agreement_fraction_equal = float(n_equal / n_total) if n_total > 0 else np.nan
            agreement_percent_equal = float(100.0 * agreement_fraction_equal) if n_total > 0 else np.nan

            # Signed discrepancy
            signed_diff_mean_overall = float(np.mean(diff_signed)) if n_total > 0 else np.nan
            signed_diff_mean_discrepancy = float(np.mean(diff_signed[~equal_mask])) if n_diff > 0 else np.nan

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
            else:
                discrepancy_mean_abs_diff   = np.nan
                discrepancy_median_abs_diff = np.nan
                discrepancy_min_abs_diff    = np.nan
                discrepancy_max_abs_diff    = np.nan
                discrepancy_q1_abs_diff     = np.nan
                discrepancy_q3_abs_diff     = np.nan
                discrepancy_std_abs_diff    = np.nan
                discrepancy_max_count       = 0

            # Counts
            agreement_count_equal = n_equal
            discrepancy_count     = n_diff

            # ------------------------------------------
            # Per-class (partition by TRUE label)
            # ------------------------------------------
            # For each true class k, compute:
            # - n (support)
            # - agree_rate (reg==clf within that true class)
            # - agree/disagree counts
            # - reg_acc_k (rounded regressor == true label)
            # - clf_acc_k (classifier == true label)
            # - signed_diff_mean_k (bias reg - clf within that true class)
            # - mean_abs_diff_k
            per_true = {}

            for k in range(1, NUM_CLASSES + 1):
                mask_k = (true_label == k)
                n_k = int(np.sum(mask_k))

                if n_k > 0:
                    agree_k = int(np.sum(equal_mask[mask_k]))
                    disagree_k = n_k - agree_k
                    agree_rate_k = float(agree_k / n_k)

                    reg_acc_k = float(np.mean(reg_preds_round[mask_k] == k))
                    clf_acc_k = float(np.mean(clf_pred_label[mask_k] == k))

                    signed_mean_k = float(np.mean(diff_signed[mask_k]))
                    mean_abs_k = float(np.mean(diff_abs[mask_k]))
                else:
                    agree_k = 0
                    disagree_k = 0
                    agree_rate_k = None
                    reg_acc_k = None
                    clf_acc_k = None
                    signed_mean_k = None
                    mean_abs_k = None

                per_true[str(k)] = {
                    "n": n_k,
                    "agree_rate": agree_rate_k,
                    "agree_count": agree_k,
                    "disagree_count": disagree_k,
                    "reg_acc": reg_acc_k,
                    "clf_acc": clf_acc_k,
                    "signed_diff_mean": signed_mean_k,
                    "mean_abs_diff": mean_abs_k,
                }
            # Compact JSON string to store in CSV (pandas will quote it automatically)
            per_class_agreement_by_true_json = json.dumps(per_true)

            # ----------------------------
            # Record this run and CHECKPOINT right away
            # ----------------------------
            row = {
                "feature_set": short_name,
                "run": run_number,
                "seed": seed,

                # Regressor metrics
                "reg_val_loss": reg_val_loss,
                "reg_val_mae": reg_val_mae,
                "reg_epochs": reg_epochs,
                "reg_time_sec": reg_time,
                "reg_pseudo_accuracy": reg_pseudo_acc,

                # Classifier metrics
                "clf_train_acc": clf_train_acc,
                "clf_val_acc": clf_val_acc,
                "clf_epochs": clf_epochs,
                "clf_time_sec": clf_time,

                # Cross-model comparison
                "agreement_mean_abs_diff": agreement_mean_abs_diff,
                "agreement_fraction_equal": agreement_fraction_equal,
                "agreement_percent_equal": agreement_percent_equal,

                # Book-keeping
                "val_size": int(val_size),

                # Signed discrepancy
                "signed_diff_mean_overall": signed_diff_mean_overall,
                "signed_diff_mean_discrepancy": signed_diff_mean_discrepancy,

                # Discrepancy-only metrics
                "discrepancy_mean_abs_diff": discrepancy_mean_abs_diff,
                "discrepancy_median_abs_diff": discrepancy_median_abs_diff,
                "discrepancy_min_abs_diff": discrepancy_min_abs_diff,
                "discrepancy_max_abs_diff": discrepancy_max_abs_diff,
                "discrepancy_q1_abs_diff": discrepancy_q1_abs_diff,
                "discrepancy_q3_abs_diff": discrepancy_q3_abs_diff,
                "discrepancy_std_abs_diff": discrepancy_std_abs_diff,
                "discrepancy_max_count": discrepancy_max_count,

                # Counts
                "agreement_count_equal": agreement_count_equal,
                "discrepancy_count": discrepancy_count,
            }
            row["per_class_agreement_by_true_json"] = per_class_agreement_by_true_json
            records.append(row)
            write_checkpoint(records, CSV_PATH)

            print(
                f"[{short_name} | run {run_number}] "
                f"reg: val_mse={reg_val_loss:.4f}  val_mae={reg_val_mae:.4f}  "
                f"pseudo_acc={reg_pseudo_acc:.3f}  |  "
                f"clf: val_acc={clf_val_acc:.3f}  |  "
                f"agreement_MAD={agreement_mean_abs_diff:.3f}  "
                f"agreement%={agreement_percent_equal:.1f}"
            )

        # end runs loop

    print("\nWrote per-run comparison metrics to:", CSV_PATH)

if __name__ == "__main__":
    main()
