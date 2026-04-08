from __future__ import annotations

import argparse
import subprocess
import textwrap
from pathlib import Path

import networkx as nx


SCRIPT_DIR = Path(__file__).resolve().parent
MAIN_BINARY = SCRIPT_DIR / "main"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent(
            """
            Example:

            python generate_network_surrogates.py \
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
    parser.add_argument(
        "-c",
        "--is_cold_start",
        action="store_true",
        help="Use a configuration-model graph with the same degree sequence as the initial state.",
    )
    parser.add_argument("-n", "--ntimes", type=int, default=10, help="Number of realizations.")
    return parser.parse_args()


def build_binary() -> Path:
    subprocess.run(["make"], cwd=SCRIPT_DIR, check=True)
    return MAIN_BINARY


def generate_surrogate(
    binary_path: Path,
    folder: Path,
    input_network_path: Path,
    beta: float,
    dimension: int,
) -> None:
    network_name = input_network_path.name
    output_path = folder / f"randomized_{network_name}"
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

    if args.is_cold_start:
        graph = nx.read_edgelist(args.input_network)
        degrees = [degree for _, degree in graph.degree()]
        if sum(degrees) % 2 != 0:
            degrees[0] += 1
        cold_start_graph = nx.configuration_model(degrees, create_using=nx.Graph)
        input_network_path = args.input_network.parent / f"configuration_graph_{args.input_network.name}"
        nx.write_edgelist(cold_start_graph, input_network_path, data=False)
    else:
        input_network_path = args.input_network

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
                generate_surrogate(binary_path, folder, input_network_path, beta, dimension)


if __name__ == "__main__":
    main()
