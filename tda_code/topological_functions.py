import gudhi as gd
import networkx as nx
import numpy as np
# from gudhi.representations.vector_methods import Entropy

def compute_extended_persistence_diagram(g):
    '''
    Computes the extended persistence diagram of a given graph
    Parameters:
    g: networkx graph with parameter "weight" in each node and edge
    '''
    d = {n: i for i, n in enumerate(g.nodes())}
    st = gd.SimplexTree()
    for n in g.nodes():
        st.insert([d[n]], filtration = g.nodes[n]['weight'])
    for u, v in g.edges():
        st.insert([d[u], d[v]], filtration=np.max([g.nodes[u]['weight'], g.nodes[v]['weight']]))
    st.extend_filtration()
    return st.extended_persistence()


def clean_diagram_0(dgm):
    '''
    Cleans a diagram of a gudhi output. Only returns dimension 0. 
    Parameters:
    dgm: gudhi diagram
    '''
    dgm0 = dgm[0] + dgm[2]
    dgm0 = np.array([np.array([elem[1][0], elem[1][1]]) for elem in dgm0 if elem[0] == 0 and elem[1][1] < np.inf])
    return dgm0

def clean_diagram_1(dgm):
    '''
    Cleans a diagram of a gudhi output. Only returns dimension 1.
    Parameters:
    dgm: gudhi diagram
    '''
    dgm1 = dgm[3]
    dgm1 = np.array([np.array([elem[1][1], elem[1][0]]) for elem in dgm1 if elem[0] == 1 and elem[1][1] < np.inf])
    return dgm1

def total_persistence(dgm):
    '''
    Computes total persistence of a diagram, only for a specific dimension.
    Parameters:
    dgm: claned diagram containing points of only a specific dimension.
    '''
    p = 0
    for elem in dgm:
        p += np.abs((elem[1] - elem[0]))
    return p

# def entropy(dgm):
#     '''
#     Computes entropy of a diagram, only for a specific dimension.
#     Parameters:
#     dgm: claned diagram containing points of only a specific dimension
#     '''
#     e = Entropy()
#     return e.fit_transform([dgm])[0][0]   