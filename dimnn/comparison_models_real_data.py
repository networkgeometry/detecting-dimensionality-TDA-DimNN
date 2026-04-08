from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from dimnn.config import (
    DEFAULT_CLASSIFIER_PREFIX,
    DEFAULT_REAL_NETWORK_FEATURES,
    DEFAULT_REGRESSION_PREFIX,
    DEFAULT_TRAINING_DATA,
    configure_gpu,
)
from tda_code.pipeline_utils import load_model_bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare classifier and regressor predictions on training and real-network feature tables."
    )
    parser.add_argument(
        "--classifier-prefix",
        type=Path,
        default=DEFAULT_CLASSIFIER_PREFIX,
        help="Classifier model bundle prefix without extension.",
    )
    parser.add_argument(
        "--regressor-prefix",
        type=Path,
        default=DEFAULT_REGRESSION_PREFIX,
        help="Regressor model bundle prefix without extension.",
    )
    parser.add_argument(
        "--training-data",
        type=Path,
        default=DEFAULT_TRAINING_DATA,
        help="Training CSV used for the in-sample comparison outputs.",
    )
    parser.add_argument(
        "--real-data",
        type=Path,
        default=DEFAULT_REAL_NETWORK_FEATURES,
        help="Feature CSV for real-network predictions.",
    )
    parser.add_argument(
        "--classified-train-output",
        type=Path,
        default=Path(__file__).resolve().parent / "classified_train_data.csv",
        help="Output CSV for training-set classifier predictions.",
    )
    parser.add_argument(
        "--classified-train-regression-output",
        type=Path,
        default=Path(__file__).resolve().parent / "classified_train_data_regression.csv",
        help="Output CSV for training-set regressor predictions.",
    )
    parser.add_argument(
        "--real-output",
        type=Path,
        default=Path(__file__).resolve().parent / "real_nets_prediction.csv",
        help="Output CSV for real-network classifier/regressor predictions.",
    )
    parser.add_argument(
        "--gpu-index",
        type=int,
        help="Optional GPU index to expose. If omitted, TensorFlow uses its default device selection.",
    )
    return parser.parse_args()


def _predict_labels(frame: pd.DataFrame, bundle) -> tuple[np.ndarray, np.ndarray]:
    inputs = bundle.scaler.transform(frame[bundle.features].to_numpy(dtype=float))
    probabilities = bundle.model.predict(inputs, verbose=0)
    return probabilities, probabilities.argmax(axis=1) + 1


def _predict_regression(frame: pd.DataFrame, bundle) -> tuple[np.ndarray, np.ndarray]:
    inputs = bundle.scaler.transform(frame[bundle.features].to_numpy(dtype=float))
    predictions = bundle.model.predict(inputs, verbose=0).flatten()
    return predictions, np.round(predictions).astype(np.int64)


def main() -> None:
    args = parse_args()
    configure_gpu(args.gpu_index)

    classifier_bundle = load_model_bundle(args.classifier_prefix)
    regressor_bundle = load_model_bundle(args.regressor_prefix)

    training_frame = pd.read_csv(args.training_data)
    _, training_clf_predictions = _predict_labels(training_frame, classifier_bundle)
    training_regression_predictions, training_regression_round = _predict_regression(
        training_frame, regressor_bundle
    )

    clf_training_output = {
        "dim": training_frame["dim"],
        "y_pred": training_clf_predictions,
    }
    reg_training_output = {
        "dim": training_frame["dim"],
        "y_pred_round": training_regression_round,
        "y_pred": training_regression_predictions,
    }
    for column in ("gamma", "beta"):
        if column in training_frame:
            clf_training_output[column] = training_frame[column]
            reg_training_output[column] = training_frame[column]

    args.classified_train_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(clf_training_output).to_csv(args.classified_train_output, index=False)
    args.classified_train_regression_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(reg_training_output).to_csv(args.classified_train_regression_output, index=False)

    real_frame = pd.read_csv(args.real_data)
    _, real_clf_predictions = _predict_labels(real_frame, classifier_bundle)
    real_regression_predictions, real_regression_round = _predict_regression(
        real_frame, regressor_bundle
    )

    if "network_name" in real_frame:
        names = real_frame["network_name"]
    elif "name" in real_frame:
        names = real_frame["name"]
    else:
        names = pd.Series([f"network_{index}" for index in range(len(real_frame))])

    real_output = pd.DataFrame(
        {
            "name": names,
            "y_pred_clf": real_clf_predictions,
            "y_reg": real_regression_predictions,
            "y_reg_round": real_regression_round,
        }
    )
    args.real_output.parent.mkdir(parents=True, exist_ok=True)
    real_output.to_csv(args.real_output, index=False)

    diff_signed = (real_regression_round - real_clf_predictions).astype(np.int64)
    diff_abs = np.abs(diff_signed).astype(np.int64)
    equal_mask = real_regression_round == real_clf_predictions
    total = int(diff_abs.size)
    equal_count = int(np.sum(equal_mask))

    training_classifier_accuracy = (
        float(np.mean(training_clf_predictions == training_frame["dim"]))
        if len(training_frame)
        else float("nan")
    )
    training_regressor_accuracy = (
        float(np.mean(training_regression_round == training_frame["dim"]))
        if len(training_frame)
        else float("nan")
    )
    agreement_percent = float(100.0 * equal_count / total) if total else float("nan")

    print(f"Training classifier accuracy: {training_classifier_accuracy:.4f}")
    print(f"Training regressor rounded accuracy: {training_regressor_accuracy:.4f}")
    print(f"Percentage agreement on real data: {agreement_percent:.2f}")

    if equal_count != total:
        discrepancies = diff_abs[~equal_mask]
        print(f"Median discrepancy: {float(np.median(discrepancies)):.2f}")
        print(f"Mean discrepancy: {float(np.mean(discrepancies)):.2f}")
        print(f"Q1 discrepancy: {float(np.percentile(discrepancies, 25)):.2f}")
        print(f"Q3 discrepancy: {float(np.percentile(discrepancies, 75)):.2f}")
        print(f"STD discrepancy: {float(np.std(discrepancies)):.2f}")
        print(f"Maximum discrepancy: {int(np.max(discrepancies))}")


if __name__ == "__main__":
    main()
