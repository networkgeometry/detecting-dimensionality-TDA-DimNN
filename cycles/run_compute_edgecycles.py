import argparse
import os
import textwrap
from tqdm import tqdm
import glob
import random

def parse_args():
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,
                                     description=textwrap.dedent("""
        Compute cycles' statistics (triangles, squares, pentagons)
    """))
    parser.add_argument('-i', '--input', type=str,
                        required=True, help="Input folder")
    parser.add_argument("-c", "--cycles", type=str, required=False, default=f"{os.path.abspath(os.getcwd())}/scripts/compute_edgecycles.for",
                        help="Path to cyclesmap script (source file, to compile)")
    parser.add_argument('-r', '--rewrite', type=bool,
                        required=False, default=False, help="Whether to rewrite the nodes' indexes to int")
    args = parser.parse_args()
    return args



def compile_cycles_script(cycles_path) -> str:
    binary_filename = cycles_path.split(".")[0] + f'_{random.randint(0, 100000)}'
    compile_command = f"gfortran -O3 {cycles_path} -o {binary_filename}"
    os.system(compile_command)
    return binary_filename



def rewrite_edgelist(path, suffix='_fixed') -> str:
    new_edgelist_path = path + suffix
    with open(path, 'r') as f, open(new_edgelist_path, 'w') as f2:
        for line in f:
            if '#' in line:
                continue
            
            edge = [v[1:] for v in line.split()]
            edge = ' '.join(edge)
            f2.write(edge + '\n')
    return new_edgelist_path


if __name__ == '__main__':
    args = parse_args()
    
    input_folder = os.path.abspath(args.input)
    
    header = ["triangles", "squares", "pentagons", "n_triangles", "n_squares", "n_pentagons"]
    cycles_path = os.path.abspath(args.cycles)
    cycles_path = compile_cycles_script(cycles_path)

    copy_command = f"cp {cycles_path} {input_folder}"
    os.system(copy_command)

    for file in tqdm(glob.glob(f"{input_folder}/*.edge")):
        if args.rewrite:
            new_file = rewrite_edgelist(file)
        else:
            new_file = file

        base_filename = os.path.basename(new_file)
        edgelist_path = base_filename

        cycles_file = os.path.split(cycles_path)[-1]

        run_command = f"cd {input_folder} && ./{cycles_file} {edgelist_path} {base_filename}.stats /home/rjankow/output.deg {base_filename}.edge_cycles"
        os.system(run_command)

        with open(f"{input_folder}/{base_filename}.stats", "r") as f:
            stats = [s.strip() for s in f.readline().strip().split(",")]
            with open(f"{input_folder}/{base_filename}.stats_all", "w") as f:
                f.write(';'.join(header) + '\n')
                f.write(';'.join(stats) + '\n')

