from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

from tqdm import tqdm

from cycles.run_compute_edgecycles_parallel import process_file
from tda_code.pipeline_utils import CYCLES_SOURCE, DEFAULT_BUILD_DIR, compile_cycles_binary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent(
            """
            Legacy sequential wrapper for cycle extraction.
            Prefer cycles/run_compute_edgecycles_parallel.py for larger batches.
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else input_dir
    edge_files = sorted(path for path in input_dir.glob(args.pattern) if path.is_file())
    if not edge_files:
        raise FileNotFoundError(f"No files matched {args.pattern!r} inside {input_dir}")

    cycles_binary = compile_cycles_binary(args.cycles_source, args.build_dir)
    for edge_file in tqdm(edge_files, desc="Computing cycle statistics"):
        process_file(edge_file, output_dir, args.rewrite, cycles_binary)


if __name__ == "__main__":
    main()
