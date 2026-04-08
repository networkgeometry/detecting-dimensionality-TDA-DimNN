import os
import argparse
import textwrap
from tqdm import tqdm
import subprocess
import networkx as nx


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
    parser.add_argument('-c', '--is_cold_start', type=bool, required=False,
                        default=False, help="Whether to generate a configuration graph from a given graph as the initial start")
    parser.add_argument('-n', '--ntimes', type=int, required=False, 
                        default=10, help="Number of realizations")
    args = parser.parse_args()
    return args

    
def generate_synthetic_network(folder, input_network_path, beta, dim):
    network_name = os.path.basename(input_network_path)
    path = f'{folder}/randomized_{network_name}'

    command = f'./main -d {dim} -b {beta*dim} -i {input_network_path} -o {path}'
    
    process = subprocess.Popen(f"{command}; echo $?", shell=True, stdout=subprocess.PIPE)
    process.wait()


if __name__ == '__main__':
    args = parse_args()
    os.system('make')

    if args.is_cold_start:
        g = nx.read_edgelist(args.input_network)
        degrees = list(dict(g.degree).values())
        if sum(degrees) % 2 != 0:
            degrees[0] += 1

        g1 = nx.configuration_model(degrees, create_using=nx.Graph)
        network_name = os.path.basename(args.input_network)
        input_network_path = f'{os.path.dirname(args.input_network)}/configuration_graph_{network_name}'
        nx.write_edgelist(g1, input_network_path)
    else:
        input_network_path = args.input_network

    for i in range(args.ntimes):
        for b in args.beta:
            for d in args.dim:
                folder = f'{args.output_folder}/beta_{str(b).replace(".", "_")}/dim{d}/i{i+10}'
                os.makedirs(folder, exist_ok=True)
                generate_synthetic_network(folder, input_network_path, b, d)