from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


DEFAULT_BETAS = "1.5"
DEFAULT_DIMS = "1,2,3,4,5"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convenience wrapper for generating surrogates for a single real-network edge list."
    )
    parser.add_argument("input_edgelist", type=Path, help="Path to the input edge list.")
    parser.add_argument("--output-folder", type=Path, help="Output directory for the generated surrogates.")
    parser.add_argument("--betas", type=str, default=DEFAULT_BETAS, help="Comma-separated beta values.")
    parser.add_argument("--dims", type=str, default=DEFAULT_DIMS, help="Comma-separated dimension values.")
    parser.add_argument("--ntimes", type=int, default=10, help="Number of realizations.")
    parser.add_argument("--processes", type=int, default=32, help="Number of worker processes.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    output_folder = (
        args.output_folder
        if args.output_folder
        else args.input_edgelist.parent / "output_email_eu"
    )
    subprocess.run(
        [
            "python3",
            str(script_dir / "generate_network_surrogates_parallel.py"),
            "-i",
            str(args.input_edgelist),
            "-o",
            str(output_folder),
            "-b",
            args.betas,
            "-d",
            args.dims,
            "-n",
            str(args.ntimes),
            "-p",
            str(args.processes),
        ],
        cwd=script_dir,
        check=True,
    )


if __name__ == "__main__":
    main()
