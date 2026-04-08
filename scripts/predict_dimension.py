from __future__ import annotations

import argparse
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from tda_code.pipeline_utils import (
    CYCLES_SOURCE,
    DEFAULT_BUILD_DIR,
    DEFAULT_CLASSIFIER_PREFIX,
    compile_cycles_binary,
    compute_feature_row_from_graph,
    load_model_bundle,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict the network dimension from a single edge list."
    )
    parser.add_argument(
        "--edge-file",
        "--edgepath",
        dest="edge_file",
        type=Path,
        required=True,
        help="Path to the input edge list.",
    )
    parser.add_argument(
        "--model-prefix",
        type=Path,
        default=DEFAULT_CLASSIFIER_PREFIX,
        help="Model bundle prefix without extension.",
    )
    parser.add_argument(
        "--cycles-source",
        type=Path,
        default=CYCLES_SOURCE,
        help="Path to cycles/compute_edgecycles.for.",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=DEFAULT_BUILD_DIR,
        help="Directory used for the compiled cycle-extraction binary.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        help="Optional path to save the computed features and prediction probabilities.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    graph = nx.read_edgelist(args.edge_file)
    cycles_binary = compile_cycles_binary(args.cycles_source, args.build_dir)
    feature_row = compute_feature_row_from_graph(graph, cycles_binary=cycles_binary)
    feature_frame = pd.DataFrame([feature_row])

    bundle = load_model_bundle(args.model_prefix)
    inputs = bundle.scaler.transform(feature_frame[bundle.features].to_numpy(dtype=float))
    probabilities = bundle.model.predict(inputs, verbose=0)
    predicted_index = int(np.argmax(probabilities, axis=1)[0])
    predicted_dimension = predicted_index + 1
    predicted_probability = float(probabilities[0][predicted_index])

    print(
        f"Predicted dimension: {predicted_dimension} "
        f"(probability={predicted_probability:.4f})"
    )

    if args.output_csv:
        output_frame = feature_frame.copy()
        output_frame["predicted_dimension"] = predicted_dimension
        output_frame["predicted_probability"] = predicted_probability
        for index, probability in enumerate(probabilities[0], start=1):
            output_frame[f"dim{index}_prob"] = float(probability)
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        output_frame.to_csv(args.output_csv, index=False)
        print(f"Wrote prediction details to {args.output_csv}")


if __name__ == "__main__":
    main()
