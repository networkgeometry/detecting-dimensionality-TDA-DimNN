import os
import sys
import networkx as nx
import tempfile
import subprocess
import pandas as pd
import argparse
import keras
from keras.models import Sequential
from keras.layers import Dense
import numpy as np

sys.path.append("tda_code/")

from topological_functions import *
from utils import *

res = subprocess.run(f'gfortran -O3 scripts/compute_edgecycles.for -o prog', shell=True)


def get_model():
    model = Sequential()
    model.add(Dense(32, input_dim=8, activation='relu'))
    #model.add(Dropout(0.4))
    model.add(Dense(64, activation='relu'))
    model.add(Dense(64, activation='relu'))
    #model.add(Dropout(0.4))
    model.add(Dense(128, activation='relu'))
    model.add(Dense(256, activation='relu'))
    model.add(Dense(512, activation='relu'))
    model.add(Dense(1024, activation='relu'))
    model.add(Dense(1024, activation='relu'))
    model.add(Dense(512, activation='relu'))
    model.add(Dense(256, activation='relu'))
    model.add(Dense(128, activation='relu'))
    #model.add(Dropout(0.4))
    model.add(Dense(64, activation='relu'))
    model.add(Dense(64, activation='relu'))
    model.add(Dense(64, activation='relu'))
    #model.add(Dropout(0.4))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(32, activation='relu'))
    #model.add(Dropout(0.4))
    model.add(Dense(16, activation='relu'))
    #model.add(Dropout(0.4))
    model.add(Dense(16, activation='relu'))
    #model.add(Dropout(0.4))
    model.add(Dense(16, activation='relu'))
    #model.add(Dropout(0.4))
    model.add(Dense(8, activation='relu'))
    model.add(Dense(8, activation='relu'))
    #model.add(Dropout(0.4))
    model.add(Dense(10, activation='softmax')) # N classes, softmax to obtain probabilities
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict the dimension from a graph edgelist using TDA descriptors."
    )
    parser.add_argument(
        "--edgepath",
        type=str,
        required=True,
        help="Path to the edgelist file representing the graph."
    )
    return parser.parse_args()


def compute_density_cycles(g: nx.Graph) -> nx.Graph:
    # Relabel edgelist, indices should start from 1
    mapping = dict(zip(g.nodes(), range(1, nx.number_of_nodes(g) + 1)))
    inverted_mapping = {value: key for key, value in mapping.items()}
    g_relabeled = nx.relabel_nodes(g, mapping)

    # Write tmp edgelists to file
    file0, tmp_edgelist = tempfile.mkstemp()
    nx.write_edgelist(g_relabeled, tmp_edgelist, data=False)

    file1, f_cycles = tempfile.mkstemp()
    file2, f_stats = tempfile.mkstemp()
    file3, f_deg = tempfile.mkstemp()
    [os.close(f) for f in [file0, file1, file2, file3]]
    
    subprocess.run(f"./prog {tmp_edgelist} {f_stats} {f_deg} {f_cycles}", shell=True)

    header = ["triangles", "squares", "pentagons",
              "n_triangles", "n_squares", "n_pentagons"]
    with open(f_stats, 'r') as f:
        stats_line = f.readline().strip()
        stats = [[float(s.strip())] for s in stats_line.split(",")]   
        df_stats = pd.DataFrame(dict(zip(header, stats)))
    
    df_cycles = pd.read_csv(f_cycles, header=None)
    df_cycles = df_cycles.drop([2, 4, 6], axis=1)
    df_cycles = df_cycles.rename(columns={0: "source", 1: "target", 3: 't', 5: 's', 7: 'p'})

    edges_t = [(src, tgt, {'weight': wt})
               for src, tgt, wt in zip(df_cycles["source"], df_cycles["target"], df_cycles["t"])]
    edges_s = [(src, tgt, {'weight': wt})
               for src, tgt, wt in zip(df_cycles["source"], df_cycles["target"], df_cycles["s"])]
    edges_p = [(src, tgt, {'weight': wt})
               for src, tgt, wt in zip(df_cycles["source"], df_cycles["target"], df_cycles["p"])]

    Gt = nx.Graph()
    Gt.add_edges_from(edges_t)

    Gs = nx.Graph()
    Gs.add_edges_from(edges_s)

    Gp = nx.Graph()
    Gp.add_edges_from(edges_p)

    return Gt, Gs, Gp, df_stats


def predict_dimension(g):
    # 1. compute density of cycles
    gt, gs, gp, stats = compute_density_cycles(g)
    
    # 2. compute TDA descriptors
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
    
    # 3. create a feature vector
    Ct, Cs, Cp = stats['triangles'][0], stats['squares'][0], stats['pentagons'][0]
    num_nodes = gt.number_of_nodes() 
    avg_degree = sum(dict(gt.degree()).values()) / num_nodes if num_nodes > 0 else 0
    df = pd.DataFrame({"num_nodes" : [num_nodes], "avg_degree" : [avg_degree], 
                    "Ct" : [Ct], "Cs" : [Cs], "Cp" : [Cp], "tp0_t" : [tp0_gt], "tp0_s" : [tp0_gs], "tp0_p" : [tp0_gp],
                    "tp1_t" : [tp1_gt], "tp1_s" : [tp1_gs], "tp1_p" : [tp1_gp]})
    print(df)
    
    # 4. run NN
    model = get_model()
    model.load_weights("base_NN_model_adam_weights.weights.h5")
    
    df = df[['num_nodes', 'avg_degree', 'Ct', 'Cs', 'Cp','tp1_t', 'tp1_s', 'tp1_p']] # select columns for prediction
    predictions = model.predict(df)
    print(predictions)
    y_hat = np.argmax(predictions, axis=1)
    y_hat = y_hat + 1
    print("Predicted dimension: ", y_hat[0], "with probability: ", format(predictions[0][y_hat[0]-1], '.4f'))

if __name__ == '__main__':    
    args = parse_args()
    g = nx.read_edgelist(args.edgepath)
    predict_dimension(g)
