from __future__ import annotations

import argparse
import textwrap
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import tempfile

from tqdm import tqdm

from tda_code.pipeline_utils import (
    CYCLE_STATS_COLUMNS,
    CYCLES_SOURCE,
    DEFAULT_BUILD_DIR,
    compile_cycles_binary,
    read_cycle_stats,
    run_cycles_binary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent(
            """
            Compute cycle statistics (triangles, squares, pentagons) for many edge lists in parallel.
            """
        ),
    )
    parser.add_argument("-i", "--input-dir", type=Path, required=True, help="Input folder.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory for .stats, .stats_all, and .edge_cycles outputs. Defaults to the input folder.",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*.edge",
        help="Glob used to select edge-list files inside the input folder.",
    )
    parser.add_argument(
        "-c",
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
        "-r",
        "--rewrite",
        action="store_true",
        help="Rewrite node labels by stripping the leading character from each token before processing.",
    )
    parser.add_argument(
        "-p",
        "--parallelism",
        type=int,
        default=16,
        help="Number of worker processes to use.",
    )
    return parser.parse_args()


def rewrite_edgelist(source_path: Path, destination_path: Path) -> None:
    with source_path.open("r", encoding="utf-8") as source, destination_path.open(
        "w", encoding="utf-8"
    ) as destination:
        for line in source:
            if "#" in line:
                continue
            rewritten = " ".join(token[1:] for token in line.split())
            destination.write(f"{rewritten}\n")


def process_file(
    edge_file: Path,
    output_dir: Path,
    rewrite: bool,
    cycles_binary: Path,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    stats_path = output_dir / f"{edge_file.name}.stats"
    stats_all_path = output_dir / f"{edge_file.name}.stats_all"
    cycles_path = output_dir / f"{edge_file.name}.edge_cycles"

    with tempfile.TemporaryDirectory(prefix="cycles-runner-") as temp_dir:
        temp_dir_path = Path(temp_dir)
        degree_path = temp_dir_path / f"{edge_file.stem}.deg"
        edge_input = edge_file
        if rewrite:
            edge_input = temp_dir_path / edge_file.name
            rewrite_edgelist(edge_file, edge_input)

        run_cycles_binary(
            edge_path=edge_input,
            stats_path=stats_path,
            cycles_path=cycles_path,
            degree_path=degree_path,
            cycles_binary=cycles_binary,
        )

    stats_frame = read_cycle_stats(stats_path)
    with stats_all_path.open("w", encoding="utf-8") as handle:
        handle.write(";".join(CYCLE_STATS_COLUMNS) + "\n")
        handle.write(";".join(str(stats_frame[column].iloc[0]) for column in CYCLE_STATS_COLUMNS) + "\n")
    return cycles_path


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else input_dir
    edge_files = sorted(path for path in input_dir.glob(args.pattern) if path.is_file())
    if not edge_files:
        raise FileNotFoundError(f"No files matched {args.pattern!r} inside {input_dir}")

    cycles_binary = compile_cycles_binary(args.cycles_source, args.build_dir)

    with ProcessPoolExecutor(max_workers=args.parallelism) as executor:
        futures = [
            executor.submit(process_file, edge_file, output_dir, args.rewrite, cycles_binary)
            for edge_file in edge_files
        ]
        for future in tqdm(futures, total=len(futures), desc="Computing cycle statistics"):
            future.result()


if __name__ == "__main__":
    main()
