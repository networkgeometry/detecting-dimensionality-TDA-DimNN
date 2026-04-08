from __future__ import annotations

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm


BETAS = "1.2,1.3,1.4,1.5,1.6,1.7,1.8,1.9,2.0,2.1,2.2,2.3,2.4,2.5,2.6,2.7,2.8,2.9,3.0"
DIMS = "1,2,3,4,5,6,7"
SCRIPT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run geometric-randomization surrogates for every subfolder in a batch."
    )
    parser.add_argument("input_folder", type=Path, help="Folder containing subdirectories with net.edge files.")
    parser.add_argument("--workers", type=int, default=48, help="Number of parallel folders to process.")
    parser.add_argument("--betas", type=str, default=BETAS, help="Comma-separated beta values.")
    parser.add_argument("--dims", type=str, default=DIMS, help="Comma-separated dimension values.")
    parser.add_argument("--ntimes", type=int, default=10, help="Number of realizations per folder.")
    return parser.parse_args()


def rewrite_edgelist(path: Path, suffix: str = "_fixed") -> Path:
    new_edgelist_path = path.with_name(f"{path.name}{suffix}")
    with path.open("r", encoding="utf-8") as source, new_edgelist_path.open(
        "w", encoding="utf-8"
    ) as destination:
        for line in source:
            if "#" in line:
                continue
            edge = [str(int(token[1:]) + 1) for token in line.split()]
            destination.write(" ".join(edge) + "\n")
    return new_edgelist_path


def process_folder(folder: Path, betas: str, dims: str, ntimes: int) -> None:
    edgelist = folder / "net.edge"
    rewritten_edgelist = rewrite_edgelist(edgelist)
    output_folder = folder / "output"
    subprocess.run(
        [
            "python3",
            str(SCRIPT_DIR / "generate_network_surrogates.py"),
            "-i",
            str(rewritten_edgelist),
            "-o",
            str(output_folder),
            "-b",
            betas,
            "-d",
            dims,
            "-n",
            str(ntimes),
        ],
        cwd=SCRIPT_DIR,
        check=True,
    )


def main() -> None:
    args = parse_args()
    folders = sorted(path for path in args.input_folder.glob("*/") if path.is_dir())
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(process_folder, folder, args.betas, args.dims, args.ntimes)
            for folder in folders
        ]
        for future in tqdm(futures, total=len(futures), desc="Generating surrogates"):
            future.result()


if __name__ == "__main__":
    main()
