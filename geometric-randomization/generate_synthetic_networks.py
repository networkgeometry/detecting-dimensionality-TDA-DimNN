import numpy as np
import os
import argparse
import textwrap
from tqdm import tqdm
import math
import networkx as nx
import subprocess


def parse_args():
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,
                                     description=textwrap.dedent("""    
    Example:

    > python generate_synthetic_networks.py \
        -o [output_folder]
        -b 1.5,2.5
        -d 1,2,3,4,5,6,7,8,9,10
        -g 2.1,2.7,3.5
        -s 1000
        -m 10
        -n 5
    """))
    parser.add_argument('-o', '--output_folder', type=str, required=True, help="Path to output folder")
    parser.add_argument('-b', '--beta', type=lambda x: [float(y) for y in x.split(',')],
                        required=True, help="Values of beta")
    parser.add_argument('-g', '--gamma', type=lambda x: [float(y) for y in x.split(',')],
                        required=True, help="Values of gamma")
    parser.add_argument('-d', '--dim', type=lambda x: [int(y) for y in x.split(',')],
                        required=True, help="Values of dimension")
    parser.add_argument('-s', '--size', type=int, required=False, 
                        default=1000, help="Size of the networks")
    parser.add_argument('-m', '--mean_degree', type=float, required=False, 
                        default=10, help="Mean degree")
    parser.add_argument('-n', '--ntimes', type=int, required=False, 
                        default=10, help="Number of realizations")
    args = parser.parse_args()
    return args


def generate_degrees(n, gamma, mean_degree):
    kappa_0 = (
        (1 - 1 / n)
        / (1 - n ** ((2 - gamma) / (gamma - 1)))
        * (gamma - 2)
        / (gamma - 1)
        * mean_degree
    )
    kappa_c = kappa_0 * n ** (1 / (gamma - 1))

    degrees = []
    for _ in range(n):
        degrees.append(math.floor(
            kappa_0
            * (1 - np.random.uniform(0, 1) * (1 - (kappa_c / kappa_0) ** (1 - gamma)))
            ** (1 / (1 - gamma)))
        )

    return degrees


def get_configuration_graph_with_degree_distribution(size, gamma, mean_degree):
    # Generate degree sequence
    degrees = generate_degrees(size, gamma, mean_degree)

    if sum(degrees) % 2 != 0:
        degrees[0] += 1 # just to make the sequence an even number

    # Create a configuration model
    g = nx.configuration_model(degrees, create_using=nx.Graph)
    return g


    
def generate_synthetic_network(folder, g, beta, dim, i):
    path = f'{folder}/net_i{i}.edge'
    nx.write_edgelist(g, path, data=False)

    command = f'./main -d {dim} -b {beta*dim} -i {path} -o {path}' # might not work
    #output = os.system(command)

    process = subprocess.Popen(f"{command}; echo $?", shell=True, stdout=subprocess.PIPE)
    process.wait()
    
    edgename = f"{folder}/{os.path.basename(path).split('.')[0]}_randomized.edge"
    return edgename


if __name__ == '__main__':
    args = parse_args()
    os.system('make')

    for g in tqdm(args.gamma):
        for i in range(args.ntimes):
            graph = get_configuration_graph_with_degree_distribution(args.size, g, args.mean_degree)

            for b in args.beta:
                for d in tqdm(args.dim):
                    folder = f'{args.output_folder}/gamma_{str(g).replace(".", "_")}/dim{d}/beta_{str(b).replace(".", "_")}/i{i}'
                    os.makedirs(folder, exist_ok=True)
                    edgefile = generate_synthetic_network(folder, graph, b, d, i)
