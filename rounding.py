import numpy as np
from utils import *
from scipy.linalg import sqrtm, eigh, cholesky

# import matplotlib.pyplot as plt


def hyperplane_rounding(n, X):
    """
    Rounds an SDP solution back to the graph solution using random hyperplanes

    Arguments:
        n (int): The number of vertices in the graph
        X (np.ndarray): Solution to the SDP
    Returns:

    """
    # print(X)
    lambd, U = eigh(X)
    lambd = np.maximum(lambd, 0)
    U = U @ np.diag(np.sqrt(lambd))
    # U = sqrtm(X)
    r = np.random.randn(n)
    partition = np.sign(U @ r)
    return partition  # partition


def compute_cut_size(edges, partition):
    """
    Compute the cut size of a graph partition.

    Args:
        edges: List of tuples representing edges, e.g., [(0, 1), (1, 2), (2, 3)]
        partition: List where partition[i] is 1 or -1, indicating which part node i belongs to

    Returns:
        int: The cut size (number of edges crossing the partition)
    """
    cut_size = 0

    for u, v in edges:
        # Check if the edge crosses the partition
        if partition[u] != partition[v]:
            cut_size += 1

    return cut_size
