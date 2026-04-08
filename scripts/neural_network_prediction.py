from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tda_code.pipeline_utils import (
    DEFAULT_CLASSIFIER_PREFIX,
    DEFAULT_REAL_NETWORK_FEATURES,
    load_model_bundle,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run batch dimension prediction from a precomputed feature CSV."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=DEFAULT_REAL_NETWORK_FEATURES,
        help="Input CSV containing the feature columns expected by the selected model.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        help="Output CSV path. Defaults to <input>_predictions.csv.",
    )
    parser.add_argument(
        "--model-prefix",
        type=Path,
        default=DEFAULT_CLASSIFIER_PREFIX,
        help="Model bundle prefix without extension.",
    )
    parser.add_argument(
        "--ood-threshold",
        type=float,
        default=3.0,
        help="Absolute z-score threshold used for the simple out-of-distribution flag.",
    )
    return parser.parse_args()


def default_output_path(input_csv: Path) -> Path:
    return input_csv.with_name(f"{input_csv.stem}_predictions{input_csv.suffix}")


def main() -> None:
    args = parse_args()
    input_csv = args.input_csv.resolve()
    output_csv = args.output_csv.resolve() if args.output_csv else default_output_path(input_csv)

    bundle = load_model_bundle(args.model_prefix)
    feature_frame = pd.read_csv(input_csv)
    inputs = feature_frame[bundle.features].to_numpy(dtype=float)
    scaled_inputs = bundle.scaler.transform(inputs)

    absolute_z_scores = np.abs(scaled_inputs)
    extreme_feature_counts = (absolute_z_scores > args.ood_threshold).sum(axis=1)

    probabilities = bundle.model.predict(scaled_inputs, verbose=0)
    predicted_dimensions = probabilities.argmax(axis=1) + 1

    output_frame = feature_frame.copy()
    output_frame["OOD_flag"] = (extreme_feature_counts > 0).astype(int)
    output_frame["n_extreme_features"] = extreme_feature_counts
    output_frame["y_pred"] = predicted_dimensions

    probability_columns = [f"dim{index + 1}_prob" for index in range(probabilities.shape[1])]
    output_frame = pd.concat(
        [
            output_frame.reset_index(drop=True),
            pd.DataFrame(probabilities, columns=probability_columns),
        ],
        axis=1,
    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_frame.to_csv(output_csv, index=False)
    print(f"Wrote predictions to {output_csv}")


if __name__ == "__main__":
    main()
