from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from keras.callbacks import EarlyStopping
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

from dimnn.config import (
    DEFAULT_TRAINING_DATA,
    FEATURE_SETS,
    HIDDEN_LAYER_SIZES,
    SET_NAMES,
    configure_gpu,
    set_global_seed,
)
from dimnn.residual_network import build_plain_mlp, build_residual_mlp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retrain classifier and regressor pairs to compare agreement metrics."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_TRAINING_DATA, help="Training CSV path.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models_and_outputs_comparison"),
        help="Directory where the comparison CSV will be written.",
    )
    parser.add_argument("--runs", type=int, default=5, help="Independent runs per feature subset.")
    parser.add_argument("--epochs", type=int, default=200, help="Maximum training epochs per run.")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size.")
    parser.add_argument("--patience", type=int, default=10, help="Early-stopping patience.")
    parser.add_argument(
        "--validation-split",
        type=float,
        default=0.2,
        help="Validation split passed to Keras.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=5e-4,
        help="AdamW learning rate shared by both models.",
    )
    parser.add_argument(
        "--gpu-index",
        type=int,
        help="Optional GPU index to expose. If omitted, TensorFlow uses its default device selection.",
    )
    return parser.parse_args()


def write_checkpoint(records: list[dict], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame.from_records(records).to_csv(csv_path, index=False)


def main() -> None:
    args = parse_args()
    configure_gpu(args.gpu_index)

    data = pd.read_csv(args.data)
    reg_labels = data["dim"].astype(np.float32).to_numpy()
    clf_labels = (data["dim"].astype(np.int64) - 1).to_numpy()
    num_classes = int(data["dim"].nunique())

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "retrain_comparison_5runs_extra.csv"
    records = pd.read_csv(csv_path).to_dict("records") if csv_path.exists() and csv_path.stat().st_size else []

    def already_done(feature_set: str, run_number: int) -> bool:
        return any(
            record.get("feature_set") == feature_set and int(record.get("run", -1)) == run_number
            for record in records
        )

    for feature_columns, short_name in zip(FEATURE_SETS, SET_NAMES):
        feature_matrix = data[feature_columns].to_numpy(dtype=np.float32)
        scaler = StandardScaler().fit(feature_matrix)
        scaled_features_master = scaler.transform(feature_matrix)
        sample_count = len(scaled_features_master)
        validation_size = int(np.floor(args.validation_split * sample_count))

        for run_idx in range(args.runs):
            run_number = run_idx + 1
            if already_done(short_name, run_number):
                print(f"Skipping {short_name} run {run_number}: already recorded")
                continue

            seed = 42 + run_idx
            set_global_seed(seed)
            permutation = np.random.default_rng(seed).permutation(sample_count)

            scaled_features = scaled_features_master[permutation]
            reg_targets = reg_labels[permutation]
            clf_targets = clf_labels[permutation]

            validation_features = scaled_features[-validation_size:]
            validation_reg_targets = reg_targets[-validation_size:]
            validation_clf_targets = clf_targets[-validation_size:]

            regressor = build_plain_mlp(
                input_dim=scaled_features.shape[1],
                hidden_layer_sizes=HIDDEN_LAYER_SIZES,
                output_dim=1,
                final_activation="linear",
            )
            regressor.compile(
                optimizer=keras.optimizers.AdamW(learning_rate=args.learning_rate),
                loss="mean_squared_error",
                metrics=[keras.metrics.MeanAbsoluteError()],
            )

            reg_early_stopping = EarlyStopping(
                monitor="val_loss",
                patience=args.patience,
                restore_best_weights=True,
                verbose=0,
            )
            start_time = time.monotonic()
            reg_history = regressor.fit(
                scaled_features,
                reg_targets,
                validation_split=args.validation_split,
                epochs=args.epochs,
                batch_size=args.batch_size,
                callbacks=[reg_early_stopping],
                verbose=2,
            )
            reg_time = time.monotonic() - start_time

            reg_predictions = regressor.predict(validation_features, verbose=0).flatten()
            reg_predictions_round = np.round(reg_predictions).astype(np.int64)
            validation_reg_labels = np.round(validation_reg_targets).astype(np.int64)
            reg_pseudo_accuracy = float(np.mean(reg_predictions_round == validation_reg_labels))

            classifier = build_residual_mlp(
                input_dim=scaled_features.shape[1],
                hidden_layer_sizes=HIDDEN_LAYER_SIZES,
                output_dim=num_classes,
                dropout_rate=0.5,
            )
            classifier.compile(
                optimizer=keras.optimizers.AdamW(learning_rate=args.learning_rate),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )

            clf_early_stopping = EarlyStopping(
                monitor="val_loss",
                patience=args.patience,
                restore_best_weights=True,
                verbose=0,
            )
            start_time = time.monotonic()
            clf_history = classifier.fit(
                scaled_features,
                clf_targets,
                validation_split=args.validation_split,
                epochs=args.epochs,
                batch_size=args.batch_size,
                callbacks=[clf_early_stopping],
                verbose=2,
            )
            clf_time = time.monotonic() - start_time

            clf_probabilities = classifier.predict(validation_features, verbose=0)
            clf_predictions = np.argmax(clf_probabilities, axis=1).astype(np.int64) + 1

            diff_signed = (reg_predictions_round - clf_predictions).astype(np.int64)
            diff_abs = np.abs(diff_signed).astype(np.int64)
            equal_mask = reg_predictions_round == clf_predictions
            total = int(diff_abs.size)
            equal_count = int(np.sum(equal_mask))
            discrepancy_count = total - equal_count

            if discrepancy_count > 0:
                discrepancies = diff_abs[~equal_mask].astype(np.int64)
                discrepancy_mean_abs_diff = float(np.mean(discrepancies))
                discrepancy_median_abs_diff = float(np.median(discrepancies))
                discrepancy_min_abs_diff = int(np.min(discrepancies))
                discrepancy_max_abs_diff = int(np.max(discrepancies))
                discrepancy_q1_abs_diff, discrepancy_q3_abs_diff = np.percentile(discrepancies, [25, 75])
                discrepancy_std_abs_diff = float(np.std(discrepancies))
                discrepancy_max_count = int(np.sum(discrepancies == discrepancy_max_abs_diff))
                signed_diff_mean_discrepancy = float(np.mean(diff_signed[~equal_mask]))
            else:
                discrepancy_mean_abs_diff = np.nan
                discrepancy_median_abs_diff = np.nan
                discrepancy_min_abs_diff = np.nan
                discrepancy_max_abs_diff = np.nan
                discrepancy_q1_abs_diff = np.nan
                discrepancy_q3_abs_diff = np.nan
                discrepancy_std_abs_diff = np.nan
                discrepancy_max_count = 0
                signed_diff_mean_discrepancy = np.nan

            true_labels = validation_clf_targets.astype(np.int64) + 1
            per_true_label = {}
            for label in range(1, num_classes + 1):
                mask = true_labels == label
                support = int(np.sum(mask))
                if support == 0:
                    per_true_label[str(label)] = {
                        "n": 0,
                        "agree_rate": None,
                        "agree_count": 0,
                        "disagree_count": 0,
                        "reg_acc": None,
                        "clf_acc": None,
                        "signed_diff_mean": None,
                        "mean_abs_diff": None,
                    }
                    continue

                per_true_label[str(label)] = {
                    "n": support,
                    "agree_rate": float(np.mean(equal_mask[mask])),
                    "agree_count": int(np.sum(equal_mask[mask])),
                    "disagree_count": int(np.sum(~equal_mask[mask])),
                    "reg_acc": float(np.mean(reg_predictions_round[mask] == label)),
                    "clf_acc": float(np.mean(clf_predictions[mask] == label)),
                    "signed_diff_mean": float(np.mean(diff_signed[mask])),
                    "mean_abs_diff": float(np.mean(diff_abs[mask])),
                }

            records.append(
                {
                    "feature_set": short_name,
                    "run": run_number,
                    "seed": seed,
                    "reg_val_loss": float(reg_history.history["val_loss"][-1]),
                    "reg_val_mae": float(reg_history.history["val_mean_absolute_error"][-1]),
                    "reg_epochs": len(reg_history.history["loss"]),
                    "reg_time_sec": reg_time,
                    "reg_pseudo_accuracy": reg_pseudo_accuracy,
                    "clf_train_acc": float(clf_history.history["accuracy"][-1]),
                    "clf_val_acc": float(clf_history.history["val_accuracy"][-1]),
                    "clf_epochs": len(clf_history.history["loss"]),
                    "clf_time_sec": clf_time,
                    "agreement_mean_abs_diff": float(np.mean(diff_abs)) if total else np.nan,
                    "agreement_fraction_equal": float(equal_count / total) if total else np.nan,
                    "agreement_percent_equal": float(100.0 * equal_count / total) if total else np.nan,
                    "val_size": validation_size,
                    "signed_diff_mean_overall": float(np.mean(diff_signed)) if total else np.nan,
                    "signed_diff_mean_discrepancy": signed_diff_mean_discrepancy,
                    "discrepancy_mean_abs_diff": discrepancy_mean_abs_diff,
                    "discrepancy_median_abs_diff": discrepancy_median_abs_diff,
                    "discrepancy_min_abs_diff": discrepancy_min_abs_diff,
                    "discrepancy_max_abs_diff": discrepancy_max_abs_diff,
                    "discrepancy_q1_abs_diff": discrepancy_q1_abs_diff,
                    "discrepancy_q3_abs_diff": discrepancy_q3_abs_diff,
                    "discrepancy_std_abs_diff": discrepancy_std_abs_diff,
                    "discrepancy_max_count": discrepancy_max_count,
                    "agreement_count_equal": equal_count,
                    "discrepancy_count": discrepancy_count,
                    "per_class_agreement_by_true_json": json.dumps(per_true_label),
                }
            )
            write_checkpoint(records, csv_path)

            print(
                f"[{short_name} | run {run_number}] "
                f"reg_pseudo_acc={reg_pseudo_accuracy:.3f} "
                f"clf_val_acc={float(clf_history.history['val_accuracy'][-1]):.3f} "
                f"agreement={float(100.0 * equal_count / total) if total else float('nan'):.1f}%"
            )

    print(f"Wrote comparison metrics to {csv_path}")


if __name__ == "__main__":
    main()
