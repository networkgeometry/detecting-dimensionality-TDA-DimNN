import os
import argparse
import textwrap
from tqdm import tqdm
import subprocess
import networkx as nx
import multiprocessing as mp


def parse_args():
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,
                                     description=textwrap.dedent("""    
    Example:

    > python generate_network_surrogates.py \
        -i [net.edge]
        -o [output_folder]
        -b 1.5,2.5
        -d 1,2,3,4,5,6,7,8,9,10
        -n 5
    """))
    parser.add_argument('-i', '--input_network', type=str, required=True, help="Path to input edgelist")
    parser.add_argument('-o', '--output_folder', type=str, required=True, help="Path to output folder")
    parser.add_argument('-b', '--beta', type=lambda x: [float(y) for y in x.split(',')],
                        required=True, help="Values of beta")
    parser.add_argument('-d', '--dim', type=lambda x: [int(y) for y in x.split(',')],
                        required=True, help="Values of dimension")
    parser.add_argument('-n', '--ntimes', type=int, required=False, 
                        default=10, help="Number of realizations")
    parser.add_argument('-p', '--processes', type=int, required=False, 
                        default=None, help="Number of parallel processes (defaults to CPU count)")
    args = parser.parse_args()
    return args

    
def generate_synthetic_network(params):
    folder, input_network_path, beta, dim = params
    network_name = os.path.basename(input_network_path)
    path = f'{folder}/randomized_{network_name}'

    command = f'./main -d {dim} -b {beta*dim} -i {input_network_path} -o {path}'
    
    process = subprocess.Popen(f"{command}; echo $?", shell=True, stdout=subprocess.PIPE)
    process.wait()


def main():
    args = parse_args()
    os.system('make')
    input_network_path = args.input_network

    # Prepare parameter combinations
    tasks = []
    for i in range(args.ntimes):
        for b in args.beta:
            for d in args.dim:
                folder = f'{args.output_folder}/beta_{str(b).replace(".", "_")}/dim{d}/i{i+10}'
                os.makedirs(folder, exist_ok=True)
                tasks.append((folder, input_network_path, b, d))

    # Use multiprocessing to parallelize network generation
    num_processes = args.processes or mp.cpu_count()
    
    with mp.Pool(processes=num_processes) as pool:
        list(tqdm(pool.imap(generate_synthetic_network, tasks), total=len(tasks), desc="Generating Networks"))


if __name__ == '__main__':
    main()