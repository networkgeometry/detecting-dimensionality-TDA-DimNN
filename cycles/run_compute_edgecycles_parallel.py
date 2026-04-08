import argparse
import os
import textwrap
from tqdm import tqdm
import glob
import random
import subprocess
from concurrent.futures import ProcessPoolExecutor


def parse_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent("""
            Compute cycles' statistics (triangles, squares, pentagons)
        """)
    )
    parser.add_argument('-i', '--input', type=str, required=True,
                        help="Input folder")
    parser.add_argument("-c", "--cycles", type=str, required=False,
                        default=f"{os.path.abspath(os.getcwd())}/scripts/compute_edgecycles.for",
                        help="Path to cyclesmap script (source file, to compile)")
    parser.add_argument('-r', '--rewrite', action='store_true',
                        help="Whether to rewrite the nodes' indexes to int")
    parser.add_argument('-p', '--parallelism', type=int, required=False, default=16,
                        help="Number of parallel workers to use.")
    return parser.parse_args()


def compile_cycles_script(cycles_path) -> str:
    """
    Compile the Fortran script once. 
    Return the path to the compiled binary.
    """
    # Instead of random, you might want a stable name for the binary 
    # (so you don't compile multiple times while debugging).
    binary_filename = os.path.splitext(cycles_path)[0] + '_compiled'
    
    compile_command = ["gfortran", "-O3", cycles_path, "-o", binary_filename]
    subprocess.run(compile_command, check=True)
    return binary_filename


def rewrite_edgelist(path, suffix='_fixed') -> str:
    """
    Rewrite the edge list with stripped node labels (remove '#', etc.).
    Return the new file's path.
    """
    new_edgelist_path = path + suffix
    with open(path, 'r') as f_in, open(new_edgelist_path, 'w') as f_out:
        for line in f_in:
            # Skip lines with '#' in them
            if '#' in line:
                continue
            # Example rewrite: remove leading char (like 'v1' -> '1')
            edge = [v[1:] for v in line.split()]
            edge = ' '.join(edge)
            f_out.write(edge + '\n')
    return new_edgelist_path

def process_file(edge_file: str, rewrite: bool, input_folder: str,
                 cycles_binary: str, header: list):
    """
    Rewrite an edge file (if requested), run the binary, 
    and compute stats for a single .edge file.
    """
    base_filename = os.path.basename(edge_file)
    # if rewrite:
        # new_file = rewrite_edgelist(edge_file)
    # else:
    new_file = edge_file

    # We'll run the binary with subprocess to avoid race conditions in `cd`.
    # Just pass `cwd=input_folder`.
    # Then all outputs & stats will be written to input_folder.
    run_args = [
        f"./{os.path.basename(cycles_binary)}",      # binary in input_folder
        os.path.basename(new_file),                  # e.g. myfile.edge or myfile.edge_fixed
        f"{base_filename}.stats",                    # stats output
        "/home/rjankow/output.deg",                  # deg file (example usage)
        f"{base_filename}.edge_cycles"               # cycles output
    ]

    subprocess.run(
        run_args,
        cwd=input_folder, 
        check=True
    )

    # Post-process: read stats, write to .stats_all
    stats_path = os.path.join(input_folder, f"{base_filename}.stats")
    out_path = os.path.join(input_folder, f"{base_filename}.stats_all")
    with open(stats_path, "r") as f_in, open(out_path, "w") as f_out:
        stats_line = f_in.readline().strip()
        stats = [s.strip() for s in stats_line.split(",")]
        f_out.write(';'.join(header) + '\n')
        f_out.write(';'.join(stats) + '\n')

def main():
    args = parse_args()
    
    input_folder = os.path.abspath(args.input)
    
    # Compile the cycles script once
    cycles_binary = compile_cycles_script(os.path.abspath(args.cycles))

    # Copy the binary to input_folder so it can be run from there
    copy_command = ["cp", cycles_binary, input_folder]
    subprocess.run(copy_command, check=True)

    # Gather all .edge files
    edge_files = glob.glob(os.path.join(input_folder, "*.edge"))

    # Header to write in .stats_all
    header = ["triangles", "squares", "pentagons",
              "n_triangles", "n_squares", "n_pentagons"]

    # Run in parallel using ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=args.parallelism) as executor:
        futures = []
        for file in edge_files:
            futures.append(
                executor.submit(
                    process_file,
                    edge_file=file,
                    rewrite=args.rewrite,
                    input_folder=input_folder,
                    cycles_binary=cycles_binary,
                    header=header
                )
            )
        
        # Use tqdm to track progress
        for _ in tqdm(futures, total=len(futures), desc="Processing files"):
            _.result()  # raises any exception occurred in the worker

if __name__ == '__main__':
    main()
