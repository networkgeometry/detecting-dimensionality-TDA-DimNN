import networkx as nx
import pandas as pd
from os import listdir
import os 

def solve_graph(G):
    '''
    Computes the blowout of a given graph with weights in the edges so that the weights are in the
    nodes of the new graph.
    Parameters:
    G: networkx graph with parameter "weight" in each node
    '''
    Gn = nx.Graph()
    #d = dict()
    change = 0
    # For every node in the original graph
    for n in G.nodes():
        # Add one new node for each of its neighbors
        neigh = [(m, G.get_edge_data(n, m)['weight']) for m in G.neighbors(n)]
        neigh = sorted(neigh, key=lambda x: x[1], reverse=True)
        previous = None
        for o, mw in enumerate(neigh):
            # They will be noted as 'nvm'
            new_node = str(n)+'v'+str(mw[0])
            Gn.add_node(new_node, weight = mw[1])
            if o == 0:
                previous = new_node
            else:
                Gn.add_edge(previous, new_node)
                previous = new_node

    # Now we add all the new edges
    # To do so, we must add an edge betwen "ivj" and "jvi" but only if i < j
    # to avoid repeated edges
    for n in Gn.nodes():
        i = n.split('v')[0]
        j = n.split('v')[1]
        if int(i) < int(j):
            Gn.add_edge(i+'v'+j, j+'v'+i)
            
    return Gn


def solve_graph2(G):
    '''
    Computes the blowout of a given graph with weights in the edges so that the weights are in the
    nodes of the new graph.
    
    Parameters:
      G: networkx graph with a "weight" attribute in each edge.
    Returns:
      Gn: A new networkx graph where for each edge (i, j) in G there are nodes (i, j) and (j, i)
          with weight equal to the original edge weight, plus additional chain edges.
    '''
    Gn = nx.Graph()

    # First, add the new nodes and the "chain" edges per original node.
    for n, neighbors in G.adjacency():
        # Get neighbor items (m, attr) and sort by descending weight.
        sorted_nbrs = sorted(neighbors.items(), key=lambda item: item[1]['weight'], reverse=True)
        chain = []
        for m, attr in sorted_nbrs:
            node_label = (n, m)  # Use tuple labels instead of strings.
            chain.append(node_label)
            Gn.add_node(node_label, weight=attr['weight'])
        # Add chain edges connecting successive nodes.
        if len(chain) > 1:
            Gn.add_edges_from(zip(chain, chain[1:]))

    # Next, add the complementary edges.
    # For each edge (i, j) in the original graph, add an edge connecting the two corresponding nodes.
    for i, j, attr in G.edges(data=True):
        node1 = (i, j)
        node2 = (j, i)
        # Only add the edge if both nodes were created (they might be missing if a node has no neighbors)
        if node1 in Gn and node2 in Gn:
            Gn.add_edge(node1, node2)
    
    return Gn

def read_graphs(base, name, option, position):
    interior = listdir(base)[position]+"/output"
    betas = listdir(base+'/'+interior)[0]
    path = base+'/'+interior
    graphs = []
    
    bbetas = []
    ddims = []
    for beta in listdir(path):
        for dim in listdir(path+'/'+beta):
            for rep in listdir(path+'/'+beta+'/'+dim):
                try:
                    #file = path+'/'+beta+'/'+dim+'/'+rep+'/'+name+'_randomized.edge'+option
                    file = path+'/'+beta+'/'+dim+'/'+rep+'/net_randomized.edge'+option
                    f = open(file, "r")
                    G = nx.Graph()
                    for l in f.readlines():
                        G.add_edge(int(l.rstrip().split()[0]), int(l.rstrip().split()[1]), weight=float(l.rstrip().split()[3]))
                    graphs.append(G)
                    bbetas.append(float('.'.join(beta.split('_')[1:])))
                    ddims.append(int(dim[3:]))

                except:
                    pass
    return graphs, bbetas, ddims

def read_graphs_csv(base, name, position):
    interior = listdir(base)[position]+"/output"
    betas = listdir(base+'/'+interior)[0]
    path = base+'/'+interior
    graphs_triangles = []
    graphs_squares = []
    graphs_pentagons = []

    bbetas = []
    ddims = []
    for beta in listdir(path):
        for dim in listdir(path+'/'+beta):
            for rep in listdir(path+'/'+beta+'/'+dim):
                file = path+'/'+beta+'/'+dim+'/'+rep+'/randomized_net.edge_cycles'
                df = pd.read_csv(file, header=None)
                df = df.drop([2, 4, 6], axis=1)
                df = df.rename(columns={0: "source", 1: "target", 3: 't', 5: 's', 7: 'p'})

                Gt = nx.Graph()
                Gt.add_nodes_from(df['source'])
                Gt.add_nodes_from(df['target'])
                edges = [(int(row['source']), int(row['target']), {'weight': row['t']}) for index, row in df.iterrows()]
                Gt.add_edges_from(edges)
                graphs_triangles.append(Gt)

                Gs = nx.Graph()
                Gs.add_nodes_from(df['source'])
                Gs.add_nodes_from(df['target'])
                edges = [(int(row['source']), int(row['target']), {'weight': row['s']}) for index, row in df.iterrows()]
                Gs.add_edges_from(edges)
                graphs_squares.append(Gs)

                Gp = nx.Graph()
                Gp.add_nodes_from(df['source'])
                Gp.add_nodes_from(df['target'])
                edges = [(int(row['source']), int(row['target']), {'weight': row['p']}) for index, row in df.iterrows()]
                Gp.add_edges_from(edges)
                graphs_pentagons.append(Gp)

                bbetas.append(float('.'.join(beta.split('_')[1:])))
                ddims.append(int(dim[3:]))

    return graphs_triangles, graphs_squares, graphs_pentagons, bbetas, ddims

def read_real_graphs_csv(base, name):
    interior = "output"
    betas = listdir(base+'/'+interior)[0]
    path = base+'/'+interior
    graphs_triangles = []
    graphs_squares = []
    graphs_pentagons = []

    bbetas = []
    ddims = []
    for beta in listdir(path):
        for dim in listdir(path+'/'+beta):
            for rep in listdir(path+'/'+beta+'/'+dim):
                file = path+'/'+beta+'/'+dim+'/'+rep+'/randomized_'+name+'.edge_cycles'
                df = pd.read_csv(file, header=None)
                df = df.drop([2, 4, 6], axis=1)
                df = df.rename(columns={0: "source", 1: "target", 3: 't', 5: 's', 7: 'p'})

                Gt = nx.Graph()
                Gt.add_nodes_from(df['source'])
                Gt.add_nodes_from(df['target'])
                edges = [(int(row['source']), int(row['target']), {'weight': row['t']}) for index, row in df.iterrows()]
                Gt.add_edges_from(edges)
                graphs_triangles.append(Gt)

                Gs = nx.Graph()
                Gs.add_nodes_from(df['source'])
                Gs.add_nodes_from(df['target'])
                edges = [(int(row['source']), int(row['target']), {'weight': row['s']}) for index, row in df.iterrows()]
                Gs.add_edges_from(edges)
                graphs_squares.append(Gs)

                Gp = nx.Graph()
                Gp.add_nodes_from(df['source'])
                Gp.add_nodes_from(df['target'])
                edges = [(int(row['source']), int(row['target']), {'weight': row['p']}) for index, row in df.iterrows()]
                Gp.add_edges_from(edges)
                graphs_pentagons.append(Gp)

                bbetas.append(float('.'.join(beta.split('_')[1:])))
                ddims.append(int(dim[3:]))

    return graphs_triangles, graphs_squares, graphs_pentagons, bbetas, ddims

def read_mother_graph_csv(base, position):
    file = base + "/" + listdir(base)[position] + '/net.edge_cycles'
    df = pd.read_csv(file, header=None)
    df = df.drop([2, 4, 6], axis=1)
    df = df.rename(columns={0: "source", 1: "target", 3: 't', 5: 's', 7: 'p'})

    Gt = nx.Graph()
    Gt.add_nodes_from(df['source'])
    Gt.add_nodes_from(df['target'])
    edges = [(int(row['source']), int(row['target']), {'weight': row['t']}) for index, row in df.iterrows()]
    Gt.add_edges_from(edges)

    Gs = nx.Graph()
    Gs.add_nodes_from(df['source'])
    Gs.add_nodes_from(df['target'])
    edges = [(int(row['source']), int(row['target']), {'weight': row['s']}) for index, row in df.iterrows()]
    Gs.add_edges_from(edges)

    Gp = nx.Graph()
    Gp.add_nodes_from(df['source'])
    Gp.add_nodes_from(df['target'])
    edges = [(int(row['source']), int(row['target']), {'weight': row['p']}) for index, row in df.iterrows()]
    Gp.add_edges_from(edges)

    return Gt, Gs, Gp

def read_real_mother_graph_csv(file):
    df = pd.read_csv(file, header=None)
    df = df.drop([2, 4, 6], axis=1)
    df = df.rename(columns={0: "source", 1: "target", 3: 't', 5: 's', 7: 'p'})

    Gt = nx.Graph()
    Gt.add_nodes_from(df['source'])
    Gt.add_nodes_from(df['target'])
    edges = [(int(row['source']), int(row['target']), {'weight': row['t']}) for index, row in df.iterrows()]
    Gt.add_edges_from(edges)

    Gs = nx.Graph()
    Gs.add_nodes_from(df['source'])
    Gs.add_nodes_from(df['target'])
    edges = [(int(row['source']), int(row['target']), {'weight': row['s']}) for index, row in df.iterrows()]
    Gs.add_edges_from(edges)

    Gp = nx.Graph()
    Gp.add_nodes_from(df['source'])
    Gp.add_nodes_from(df['target'])
    edges = [(int(row['source']), int(row['target']), {'weight': row['p']}) for index, row in df.iterrows()]
    Gp.add_edges_from(edges)

    return Gt, Gs, Gp 


def read_unweighted_graphs(base, position):
    interior = listdir(base)[position] + "/output"
    path = base + '/' + interior
    graphs = []

    bbetas = []
    ddims = []
    for beta in listdir(path):
        for dim in listdir(path + '/' + beta):
            for rep in listdir(path + '/' + beta + '/' + dim):
                try:
                    # file = path + '/' + beta + '/' + dim + '/' + rep + '/' + name + '_randomized.edge'
                    file = path + '/' + beta + '/' + dim + '/' + rep + '/net_randomized.edge_fixed'
                    f = open(file, "r")
                    G = nx.Graph()
                    for l in f.readlines():
                        G.add_edge(int(l.rstrip().split()[0]), int(l.rstrip().split()[1]))
                    graphs.append(G)
                    bbetas.append(float('.'.join(beta.split('_')[1:])))
                    ddims.append(int(dim[3:]))

                except:
                    pass
    return graphs, bbetas, ddims

def read_mother_graph_unweighted(base, position):
    file = base + "/" + listdir(base)[position] + '/net.edge_fixed'
    f = open(file, "r")
    G0 = nx.Graph()
    for l in f.readlines():
        G0.add_edge(int(l.rstrip().split()[0]), int(l.rstrip().split()[1]))
    return G0


def read_mother_graph(base, position):
    file = base + "/" + listdir(base)[position]+'/net.edge_triangles'
    f = open(file, "r")
    Gt = nx.Graph()
    for l in f.readlines():
        Gt.add_edge(int(l.rstrip().split()[0]), int(l.rstrip().split()[1]), weight=float(l.rstrip().split()[3]))

    file = base + "/" + listdir(base)[position]+'/net.edge_squares'
    f = open(file, "r")
    Gs = nx.Graph()
    for l in f.readlines():
        Gs.add_edge(int(l.rstrip().split()[0]), int(l.rstrip().split()[1]), weight=float(l.rstrip().split()[3]))

    file = base + "/" + listdir(base)[position]+'/net.edge_pentagons'
    f = open(file, "r")
    Gp = nx.Graph()
    for l in f.readlines():
        Gp.add_edge(int(l.rstrip().split()[0]), int(l.rstrip().split()[1]), weight=float(l.rstrip().split()[3]))

    return Gt, Gs, Gp