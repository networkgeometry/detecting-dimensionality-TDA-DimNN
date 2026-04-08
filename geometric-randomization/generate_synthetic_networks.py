from __future__ import annotations

import argparse
import math
import subprocess
import textwrap
from pathlib import Path

import networkx as nx
import numpy as np
from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
MAIN_BINARY = SCRIPT_DIR / "main"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent(
            """
            Example:

            python generate_synthetic_networks.py \
                -o [output_folder] \
                -b 1.5,2.5 \
                -d 1,2,3,4,5,6,7,8,9,10 \
                -g 2.1,2.7,3.5 \
                -s 1000 \
                -m 10 \
                -n 5
            """
        ),
    )
    parser.add_argument("-o", "--output_folder", type=Path, required=True, help="Path to output folder.")
    parser.add_argument(
        "-b",
        "--beta",
        type=lambda value: [float(item) for item in value.split(",")],
        required=True,
        help="Values of beta.",
    )
    parser.add_argument(
        "-g",
        "--gamma",
        type=lambda value: [float(item) for item in value.split(",")],
        required=True,
        help="Values of gamma.",
    )
    parser.add_argument(
        "-d",
        "--dim",
        type=lambda value: [int(item) for item in value.split(",")],
        required=True,
        help="Values of dimension.",
    )
    parser.add_argument("-s", "--size", type=int, default=1000, help="Size of the networks.")
    parser.add_argument("-m", "--mean_degree", type=float, default=10, help="Mean degree.")
    parser.add_argument("-n", "--ntimes", type=int, default=10, help="Number of realizations.")
    return parser.parse_args()


def build_binary() -> Path:
    subprocess.run(["make"], cwd=SCRIPT_DIR, check=True)
    return MAIN_BINARY


def generate_degrees(size: int, gamma: float, mean_degree: float) -> list[int]:
    kappa_0 = (
        (1 - 1 / size)
        / (1 - size ** ((2 - gamma) / (gamma - 1)))
        * (gamma - 2)
        / (gamma - 1)
        * mean_degree
    )
    kappa_c = kappa_0 * size ** (1 / (gamma - 1))

    degrees = []
    for _ in range(size):
        sampled = kappa_0 * (
            1 - np.random.uniform(0, 1) * (1 - (kappa_c / kappa_0) ** (1 - gamma))
        ) ** (1 / (1 - gamma))
        degrees.append(math.floor(sampled))
    return degrees


def get_configuration_graph_with_degree_distribution(
    size: int,
    gamma: float,
    mean_degree: float,
) -> nx.Graph:
    degrees = generate_degrees(size, gamma, mean_degree)
    if sum(degrees) % 2 != 0:
        degrees[0] += 1
    return nx.configuration_model(degrees, create_using=nx.Graph)


def generate_synthetic_network(
    binary_path: Path,
    folder: Path,
    graph: nx.Graph,
    beta: float,
    dimension: int,
    replica_index: int,
) -> Path:
    edge_path = folder / f"net_i{replica_index}.edge"
    nx.write_edgelist(graph, edge_path, data=False)
    subprocess.run(
        [
            str(binary_path),
            "-d",
            str(dimension),
            "-b",
            str(beta * dimension),
            "-i",
            str(edge_path),
            "-o",
            str(edge_path),
        ],
        cwd=SCRIPT_DIR,
        check=True,
    )
    return folder / f"{edge_path.stem}_randomized.edge"


def main() -> None:
    args = parse_args()
    binary_path = build_binary()

    for gamma in tqdm(args.gamma, desc="Gamma values"):
        for replica_index in range(args.ntimes):
            graph = get_configuration_graph_with_degree_distribution(
                args.size, gamma, args.mean_degree
            )
            for beta in args.beta:
                for dimension in tqdm(args.dim, desc="Dimensions", leave=False):
                    folder = (
                        args.output_folder
                        / f"gamma_{str(gamma).replace('.', '_')}"
                        / f"dim{dimension}"
                        / f"beta_{str(beta).replace('.', '_')}"
                        / f"i{replica_index}"
                    )
                    folder.mkdir(parents=True, exist_ok=True)
                    generate_synthetic_network(
                        binary_path=binary_path,
                        folder=folder,
                        graph=graph,
                        beta=beta,
                        dimension=dimension,
                        replica_index=replica_index,
                    )


if __name__ == "__main__":
    main()
