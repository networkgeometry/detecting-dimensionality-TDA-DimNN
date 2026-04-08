from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge per-network TDA CSV files into a single training table."
    )
    parser.add_argument(
        "--input-glob",
        type=str,
        default="Results_tda/*.csv",
        help="Glob expression selecting the per-network CSV files to merge.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("data_for_training_new_04_04_25.csv"),
        help="Path for the merged CSV output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_files = [Path(path) for path in sorted(glob.glob(args.input_glob))]
    if not input_files:
        raise FileNotFoundError(f"No files matched {args.input_glob!r}")

    merged = pd.concat((pd.read_csv(path) for path in input_files), ignore_index=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.output_csv, index=False)
    print(f"Merged {len(input_files)} files into {args.output_csv}")


if __name__ == "__main__":
    main()
