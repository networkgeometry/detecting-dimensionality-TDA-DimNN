from __future__ import annotations

import argparse
import multiprocessing as mp
import subprocess
import textwrap
from pathlib import Path

from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
MAIN_BINARY = SCRIPT_DIR / "main"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent(
            """
            Example:

            python generate_network_surrogates_parallel.py \
                -i [net.edge] \
                -o [output_folder] \
                -b 1.5,2.5 \
                -d 1,2,3,4,5,6,7,8,9,10 \
                -n 5
            """
        ),
    )
    parser.add_argument("-i", "--input_network", type=Path, required=True, help="Path to input edgelist.")
    parser.add_argument("-o", "--output_folder", type=Path, required=True, help="Path to output folder.")
    parser.add_argument(
        "-b",
        "--beta",
        type=lambda value: [float(item) for item in value.split(",")],
        required=True,
        help="Values of beta.",
    )
    parser.add_argument(
        "-d",
        "--dim",
        type=lambda value: [int(item) for item in value.split(",")],
        required=True,
        help="Values of dimension.",
    )
    parser.add_argument("-n", "--ntimes", type=int, default=10, help="Number of realizations.")
    parser.add_argument(
        "-p",
        "--processes",
        type=int,
        default=None,
        help="Number of parallel processes. Defaults to the CPU count.",
    )
    return parser.parse_args()


def build_binary() -> Path:
    subprocess.run(["make"], cwd=SCRIPT_DIR, check=True)
    return MAIN_BINARY


def generate_surrogate(params: tuple[Path, Path, Path, float, int]) -> None:
    binary_path, folder, input_network_path, beta, dimension = params
    output_path = folder / f"randomized_{input_network_path.name}"
    subprocess.run(
        [
            str(binary_path),
            "-d",
            str(dimension),
            "-b",
            str(beta * dimension),
            "-i",
            str(input_network_path),
            "-o",
            str(output_path),
        ],
        cwd=SCRIPT_DIR,
        check=True,
    )


def main() -> None:
    args = parse_args()
    binary_path = build_binary()

    tasks = []
    for replica_index in range(args.ntimes):
        for beta in args.beta:
            for dimension in args.dim:
                folder = (
                    args.output_folder
                    / f"beta_{str(beta).replace('.', '_')}"
                    / f"dim{dimension}"
                    / f"i{replica_index + 10}"
                )
                folder.mkdir(parents=True, exist_ok=True)
                tasks.append((binary_path, folder, args.input_network, beta, dimension))

    process_count = args.processes or mp.cpu_count()
    with mp.Pool(processes=process_count) as pool:
        list(tqdm(pool.imap(generate_surrogate, tasks), total=len(tasks), desc="Generating networks"))


if __name__ == "__main__":
    main()
