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
from dimnn.residual_network import build_plain_mlp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train regression MLPs over all published feature subsets."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_TRAINING_DATA, help="Training CSV path.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models_and_outputs_regression"),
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


def main() -> None:
    args = parse_args()
    configure_gpu(args.gpu_index)

    data = pd.read_csv(args.data)
    labels = data["dim"].astype(np.float32).to_numpy()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "results_regression_5runs.csv"
    model_template = "regression_columns_{name}"
    records: list[dict] = []

    for feature_columns, short_name in zip(FEATURE_SETS, SET_NAMES):
        feature_matrix = data[feature_columns].to_numpy(dtype=np.float32)
        scaler = StandardScaler().fit(feature_matrix)
        scaled_features = scaler.transform(feature_matrix)

        best_val_loss = np.inf
        best_model = None
        best_seed = None

        for run_idx in range(args.runs):
            seed = 42 + run_idx
            set_global_seed(seed)

            model = build_plain_mlp(
                input_dim=len(feature_columns),
                hidden_layer_sizes=HIDDEN_LAYER_SIZES,
                output_dim=1,
                dropout_rate=0.0,
                final_activation="linear",
            )
            model.compile(
                optimizer=keras.optimizers.AdamW(learning_rate=args.learning_rate),
                loss="mean_squared_error",
                metrics=[keras.metrics.MeanAbsoluteError()],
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

            val_loss = float(history.history["val_loss"][-1])
            val_mae = float(history.history["val_mean_absolute_error"][-1])
            epochs_run = len(history.history["loss"])
            records.append(
                {
                    "feature_set": short_name,
                    "run": run_idx + 1,
                    "val_loss": val_loss,
                    "val_mae": val_mae,
                    "epochs": epochs_run,
                    "time_sec": elapsed,
                }
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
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

        print(f"Saved {short_name} (best seed={best_seed}, val_loss={best_val_loss:.3f})")

    pd.DataFrame.from_records(records).to_csv(csv_path, index=False)
    print(f"Wrote summary metrics to {csv_path}")


if __name__ == "__main__":
    main()
