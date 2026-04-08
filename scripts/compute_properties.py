from __future__ import annotations

import argparse
from pathlib import Path

import networkx as nx
import pandas as pd
from tqdm import tqdm

from tda_code.pipeline_utils import (
    CYCLES_SOURCE,
    DEFAULT_BUILD_DIR,
    compile_cycles_binary,
    compute_feature_row_from_graph,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute TDA-based feature tables for a directory of edge lists."
    )
    parser.add_argument(
        "--edge-dir",
        "--edgepath",
        dest="edge_dir",
        type=Path,
        required=True,
        help="Directory containing the input edge lists.",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*.edge",
        help="Glob used to select edge-list files inside the input directory.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        help="Output CSV path. Defaults to <edge-dir-name>_properties.csv in the current directory.",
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
    return parser.parse_args()


def default_output_path(edge_dir: Path) -> Path:
    return Path.cwd() / f"{edge_dir.resolve().name}_properties.csv"


def main() -> None:
    args = parse_args()
    edge_dir = args.edge_dir.resolve()
    output_csv = args.output_csv.resolve() if args.output_csv else default_output_path(edge_dir)

    edge_files = sorted(path for path in edge_dir.glob(args.pattern) if path.is_file())
    if not edge_files:
        raise FileNotFoundError(
            f"No files matched pattern {args.pattern!r} inside {edge_dir}"
        )

    cycles_binary = compile_cycles_binary(args.cycles_source, args.build_dir)

    graphs_by_size: list[tuple[Path, int, nx.Graph]] = []
    for edge_file in tqdm(edge_files, desc="Indexing edge lists"):
        graph = nx.read_edgelist(edge_file)
        graphs_by_size.append((edge_file, graph.number_of_nodes(), graph))

    graphs_by_size.sort(key=lambda item: item[1])

    rows = []
    for edge_file, _, graph in tqdm(graphs_by_size, desc="Computing TDA features"):
        row = compute_feature_row_from_graph(graph, cycles_binary=cycles_binary)
        row["name"] = edge_file.name
        rows.append(row)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)
    print(f"Wrote {len(rows)} rows to {output_csv}")


if __name__ == "__main__":
    main()
