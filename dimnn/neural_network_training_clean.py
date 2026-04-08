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
from dimnn.residual_network import build_residual_mlp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train residual classifiers over all published feature subsets."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_TRAINING_DATA, help="Training CSV path.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models_and_outputs"),
        help="Directory where models and summary CSVs will be written.",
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
        help="AdamW learning rate.",
    )
    parser.add_argument(
        "--gpu-index",
        type=int,
        help="Optional GPU index to expose. If omitted, TensorFlow uses its default device selection.",
    )
    return parser.parse_args()


def write_checkpoint(records: list[dict], csv_path: Path) -> None:
    pd.DataFrame.from_records(records).to_csv(csv_path, index=False)


def main() -> None:
    args = parse_args()
    configure_gpu(args.gpu_index)

    data = pd.read_csv(args.data)
    labels = data["dim"] - 1
    num_classes = labels.nunique()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "results_adamw_5times.csv"
    model_template = "adamw_columns_{name}"

    if csv_path.exists() and csv_path.stat().st_size:
        records = pd.read_csv(csv_path).to_dict("records")
    else:
        records = []

    for feature_columns, short_name in zip(FEATURE_SETS, SET_NAMES):
        if any(record["feature_set"] == short_name for record in records):
            print(f"Skipping {short_name}: results already present in {csv_path.name}")
            continue

        feature_matrix = data[feature_columns].to_numpy(dtype=np.float32)
        scaler = StandardScaler().fit(feature_matrix)
        scaled_features = scaler.transform(feature_matrix)

        best_val_acc = -np.inf
        best_model = None
        best_seed = None

        for run_idx in range(args.runs):
            seed = 42 + run_idx
            set_global_seed(seed)

            model = build_residual_mlp(
                input_dim=len(feature_columns),
                hidden_layer_sizes=HIDDEN_LAYER_SIZES,
                output_dim=num_classes,
                dropout_rate=0.5,
            )
            model.compile(
                optimizer=keras.optimizers.AdamW(learning_rate=args.learning_rate),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )

            early_stopping = EarlyStopping(
                monitor="val_loss",
                patience=args.patience,
                restore_best_weights=True,
                verbose=0,
            )

            start_time = time.monotonic()
            history = model.fit(
                scaled_features,
                labels,
                validation_split=args.validation_split,
                epochs=args.epochs,
                batch_size=args.batch_size,
                callbacks=[early_stopping],
                verbose=2,
            )
            elapsed = time.monotonic() - start_time

            train_acc = float(history.history["accuracy"][-1])
            val_acc = float(history.history["val_accuracy"][-1])
            epochs_run = len(history.history["loss"])

            records.append(
                {
                    "feature_set": short_name,
                    "run": run_idx + 1,
                    "train_acc": train_acc,
                    "val_acc": val_acc,
                    "epochs": epochs_run,
                    "time_sec": elapsed,
                }
            )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model = model
                best_seed = seed

        keras_path = output_dir / f"{model_template.format(name=short_name)}.keras"
        h5_path = output_dir / f"{model_template.format(name=short_name)}.h5"
        best_model.save(keras_path, include_optimizer=False)
        best_model.save(h5_path, include_optimizer=False)

        with keras_path.with_suffix(".scaler.json").open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "mean": scaler.mean_.tolist(),
                    "scale": scaler.scale_.tolist(),
                    "features": feature_columns,
                },
                handle,
            )
        with keras_path.with_suffix(".features.json").open("w", encoding="utf-8") as handle:
            json.dump({"features": feature_columns}, handle)

        write_checkpoint(records, csv_path)
        print(f"Saved {short_name} (best seed={best_seed}, val_acc={best_val_acc:.3f})")


if __name__ == "__main__":
    main()
