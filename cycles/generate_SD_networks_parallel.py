from __future__ import annotations

import argparse
import itertools
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm
from yaml import safe_load

from tda_code.pipeline_utils import DEFAULT_BUILD_DIR, REPO_ROOT


SD_SOURCE = REPO_ROOT / "SD-model" / "src" / "generatingSD_unix.cpp"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic S^D networks from a YAML configuration file."
    )
    parser.add_argument("config", type=Path, help="Path to the YAML config file.")
    parser.add_argument("output_dir", type=Path, help="Directory where generated networks will be written.")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(32, os.cpu_count() or 1),
        help="Number of worker processes to use.",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=DEFAULT_BUILD_DIR,
        help="Directory used for the compiled genSD binary.",
    )
    parser.add_argument(
        "--binary",
        type=Path,
        help="Optional path to an existing genSD binary. If omitted, one is compiled automatically.",
    )
    parser.add_argument(
        "--replica-offset",
        type=int,
        default=50,
        help="Offset applied to the replica index in output filenames. Defaults to the legacy value 50.",
    )
    return parser.parse_args()


def compile_generator_binary(build_dir: Path) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    binary_path = build_dir / "genSD"
    if binary_path.exists() and binary_path.stat().st_mtime >= SD_SOURCE.stat().st_mtime:
        return binary_path

    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            str(SD_SOURCE),
            "-lboost_system",
            "-lboost_math_c99",
            "-o",
            str(binary_path),
        ],
        check=True,
    )
    return binary_path


def run_generator(binary_path: Path, output_dir: Path, replica_index: int, params: tuple) -> tuple:
    size, gamma, kmean, beta, dimension = params
    output_prefix = (
        output_dir
        / f"net_N{size}_k{kmean}_gamma{gamma}_beta{beta}_dim{dimension}_i{replica_index}"
    )
    subprocess.run(
        [
            str(binary_path),
            "-b",
            str(dimension * beta),
            "-d",
            str(dimension),
            "-n",
            str(size),
            "-k",
            str(kmean),
            "-g",
            str(gamma),
            "-o",
            str(output_prefix),
        ],
        check=True,
    )
    return size, gamma, kmean, beta, dimension


def main() -> None:
    args = parse_args()
    config = safe_load(args.config.read_text(encoding="utf-8"))
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    binary_path = args.binary.resolve() if args.binary else compile_generator_binary(args.build_dir.resolve())
    parameter_grid = list(
        itertools.product(
            config["size"],
            config["gamma"],
            config["kmean"],
            config["beta"],
            config["dimension"],
        )
    )

    progress = tqdm(total=len(parameter_grid) * config["ntimes"], desc="Generating synthetic networks")
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = []
        for replica in range(config["ntimes"]):
            replica_index = replica + args.replica_offset
            for params in parameter_grid:
                futures.append(
                    executor.submit(run_generator, binary_path, output_dir, replica_index, params)
                )

        for future in as_completed(futures):
            size, gamma, kmean, beta, dimension = future.result()
            progress.update()
            progress.set_postfix(
                {
                    "n": size,
                    "gamma": gamma,
                    "kmean": kmean,
                    "beta": beta,
                    "dimension": dimension,
                }
            )

    progress.close()


if __name__ == "__main__":
    main()
