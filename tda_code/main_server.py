import pandas as pd
import glob
import re
import os
import pymp
import math
import numpy as np
import networkx as nx

from utils import solve_graph, read_real_mother_graph_csv
from topological_functions import compute_extended_persistence_diagram, clean_diagram_0, clean_diagram_1, total_persistence

def main():
    output_dir = '../Results_tda/'
    input_dir = '../output_SD_example_66realizations/'

    os.makedirs(output_dir, exist_ok=True)

    files = glob.glob(f"{input_dir}/*.edge_cycles")
    with pymp.Parallel(32) as p:
        for file in p.iterate(files):
            name = os.path.basename(file.removesuffix(".edge.edge_cycles"))  
            #If the file is already processed, skip it 
            
            # if os.path.exists(output_dir + name + "_tp_poligons_info.csv"):
                # continue 

            stats = pd.read_csv(f"{input_dir}" + name + ".edge.stats_all", sep=';')
            Ct, Cs, Cp = stats['triangles'][0], stats['squares'][0], stats['pentagons'][0]

            pattern = r'net_N(\d+)_k(\d+)_gamma([\d.]+)_beta([\d.]+)_dim(\d+)_i(\d+)'
            match = re.match(pattern, name)
            N, k, gamma, beta, dim, i = match.groups()

            # Reading the graphs
            gt, gs, gp = read_real_mother_graph_csv(file)
            # Solving the graph
            gt_solved = solve_graph(gt)
            gs_solved = solve_graph(gs)
            gp_solved = solve_graph(gp)

            # Computing the persistence diagrams
            diagram_gt = compute_extended_persistence_diagram(gt_solved)
            diagram_gs = compute_extended_persistence_diagram(gs_solved)
            diagram_gp = compute_extended_persistence_diagram(gp_solved)

            # Cleaning the diagrams
            diagram_0_gt = clean_diagram_0(diagram_gt)
            diagram_1_gt = clean_diagram_1(diagram_gt)
            diagram_0_gs = clean_diagram_0(diagram_gs)
            diagram_1_gs = clean_diagram_1(diagram_gs)
            diagram_0_gp = clean_diagram_0(diagram_gp)
            diagram_1_gp = clean_diagram_1(diagram_gp)

            # Computing the total persistence
            tp0_gt = total_persistence(diagram_0_gt)
            tp0_gs = total_persistence(diagram_0_gs)
            tp0_gp = total_persistence(diagram_0_gp)
            tp1_gt = total_persistence(diagram_1_gt)
            tp1_gs = total_persistence(diagram_1_gs)
            tp1_gp = total_persistence(diagram_1_gp)

            N = int(N)
            degrees = list(dict(gt.degree()).values())
            avg_degree = sum(degrees) / N

            # Compute the standard deviation of the degree distribution
            variance = sum((d - avg_degree) ** 2 for d in degrees) / N
            std_dev = math.sqrt(variance)
            # Coefficient of Variation (CV)
            CV = std_dev / avg_degree

            # Normalized Second Moment: <k^2>/<k>^2
            second_moment = sum(d ** 2 for d in degrees) / N
            normalized_second_moment = second_moment / (avg_degree ** 2)

            # Min and max degreee
            min_k = np.min(degrees)
            max_k = np.max(degrees)

            # Average neighbour degree>
            avg_knn = np.mean(list(dict(nx.average_neighbor_degree(gt)).values()))

            # Saving the results
            df = pd.DataFrame({"gamma" : [gamma], "beta" : [beta], "dim" : [dim], "num_nodes" : [N], "avg_degree" : [k], "avg_degree_gen": [avg_degree],
                                "CV": [CV], "normalized_second_moment": [normalized_second_moment], 'min_k': [min_k], 'max_k': [max_k], 'avg_knn': [avg_knn],
                            "Ct" : [Ct], "Cs" : [Cs], "Cp" : [Cp], "tp0_t" : [tp0_gt], "tp0_s" : [tp0_gs], "tp0_p" : [tp0_gp],
                            "tp1_t" : [tp1_gt], "tp1_s" : [tp1_gs], "tp1_p" : [tp1_gp]})
            df.to_csv(output_dir + name + "_tp_poligons_info.csv", index=False)

main()
