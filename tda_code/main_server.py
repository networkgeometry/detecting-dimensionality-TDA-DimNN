from __future__ import annotations

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from tda_code.pipeline_utils import compute_feature_row_from_cycles_file


NETWORK_PATTERN = re.compile(
    r"net_N(?P<num_nodes>\d+)_k(?P<avg_degree>[\d.]+)_gamma(?P<gamma>[\d.]+)"
    r"_beta(?P<beta>[\d.]+)_dim(?P<dim>\d+)_i(?P<replica>\d+)"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute per-network TDA CSV files from precomputed .edge_cycles files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing .edge_cycles and matching .stats_all files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Results_tda"),
        help="Directory where the per-network CSV files will be written.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of worker processes. Defaults to the Python executor default.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip outputs that already exist in the output directory.",
    )
    return parser.parse_args()


def _network_name_from_cycles_file(cycles_file: Path) -> str:
    if cycles_file.name.endswith(".edge.edge_cycles"):
        return cycles_file.name.removesuffix(".edge.edge_cycles")
    if cycles_file.name.endswith(".edge_cycles"):
        return cycles_file.name.removesuffix(".edge_cycles").removesuffix(".edge")
    raise ValueError(f"Unexpected cycles filename: {cycles_file.name}")


def _stats_path_from_cycles_file(cycles_file: Path) -> Path:
    edge_name = cycles_file.name.removesuffix(".edge_cycles")
    return cycles_file.with_name(f"{edge_name}.stats_all")


def process_cycles_file(cycles_file: Path, output_dir: Path, skip_existing: bool) -> Path | None:
    network_name = _network_name_from_cycles_file(cycles_file)
    output_path = output_dir / f"{network_name}_tp_poligons_info.csv"
    if skip_existing and output_path.exists():
        return None

    stats_path = _stats_path_from_cycles_file(cycles_file)
    feature_row = compute_feature_row_from_cycles_file(cycles_file, stats_path)
    empirical_avg_degree = feature_row["avg_degree"]

    match = NETWORK_PATTERN.fullmatch(network_name)
    if not match:
        raise ValueError(f"Could not parse network metadata from {network_name}")

    feature_row.update(
        {
            "gamma": float(match.group("gamma")),
            "beta": float(match.group("beta")),
            "dim": int(match.group("dim")),
            "num_nodes": int(match.group("num_nodes")),
            "avg_degree": float(match.group("avg_degree")),
            "avg_degree_gen": empirical_avg_degree,
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([feature_row]).to_csv(output_path, index=False)
    return output_path


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    cycles_files = sorted(input_dir.glob("*.edge_cycles"))
    if not cycles_files:
        raise FileNotFoundError(f"No .edge_cycles files found in {input_dir}")

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(process_cycles_file, cycles_file, output_dir, args.skip_existing)
            for cycles_file in cycles_files
        ]
        for future in tqdm(futures, total=len(futures), desc="Writing TDA feature CSVs"):
            future.result()


if __name__ == "__main__":
    main()
