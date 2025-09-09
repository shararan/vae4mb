import numpy as np
from utils import *
from gw import *
from rounding import *


def generate_random_graphs(n, num_graphs, edge_prob=0.5):
    """
    Generate a list of random undirected graphs, with number
    of nodes = n

    Returns:

    """

    graphs = []
    edges = [(i, j, 1) for i in range(n) for j in range(i + 1, n)]

    for i in range(num_graphs):
        g = [e for e in edges if np.random.rand() < edge_prob]
        graphs.append(g)

    return graphs


def compute_max_cuts_brute_force(graphs):
    """
    Computes the ground truth MAXCUTS for a list of graphs

    Returns:

    """
    return [max_cut_brute_force(g) for g in graphs]


def compute_max_cuts_gw(n, graphs, has_weights=False):
    """
    Uses the Goemann-Williamson algorithm to compute MAXCUT
    on a list of graphs

    Returns:

    """
    gw_maxcuts = []
    for g in graphs:
        X = goemann_williamson(n, g, has_weights)
        partition = hyperplane_rounding(n, X)
        # X = np.clip(X, -1, 1)
        # if has_weights:
        #     # mcut = np.sum([np.arccos(X[i, j]) / np.pi for (i, j, _) in g])
        #     mcut = np.sum([(1 - X[i, j]) / 2 for (i, j, _) in g])
        # else:
        #     # mcut = np.sum([np.arccos(X[i, j]) / np.pi for (i, j) in g])
        #     mcut = np.sum([(1 - X[i, j]) / 2 for (i, j) in g])
        mcut = compute_cut_size(g, partition)
        gw_maxcuts.append(mcut)

    return gw_maxcuts


def compute_max_cuts_mb(n, graphs, delta, d):
    """
    Uses Miniature building to compute MAXCUT on a list
    of graphs

    Returns:

    """
    mb_maxcuts = []
    for g in graphs:
        X = goemann_williamson(n, g, True)
        mb = miniature_rounding(X, g, n, delta=delta, d=d)
        mb_maxcuts.append(mb)
    return mb_maxcuts
