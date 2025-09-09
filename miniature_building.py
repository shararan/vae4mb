import numpy as np
from sklearn.cluster import DBSCAN
from collections import defaultdict
from gw import *
from scipy.linalg import sqrtm, eigh, cholesky
import itertools
from typing import Dict, Tuple, List, Set, Union


def prune_graph_and_embeddings(U, U_star, edges, delta):
    n = U.shape[0]

    norms_star = np.linalg.norm(U_star, axis=1)
    failed_vertices = set(
        np.where((norms_star < 1 - delta) | (norms_star > 1 + delta))[0]
    )
    surviving_vertices = sorted(set(range(n)) - failed_vertices)

    U_pruned = U[surviving_vertices, :]
    U_star_pruned = U_star[surviving_vertices, :]

    index_map = {old: new for new, old in enumerate(surviving_vertices)}

    edges_pruned = []
    for i, j in edges:
        if i in failed_vertices or j in failed_vertices:
            continue
        diff = abs(U_star[i] @ U_star[j] - U[i] @ U[j])
        if diff <= delta:
            edges_pruned.append((index_map[i], index_map[j]))

    return U_star_pruned, edges_pruned, surviving_vertices


def cluster_and_contract(U_star_pruned, edges_pruned, delta):

    if U_star_pruned.shape[0] == 0:
        return np.array([]), {}, 0

    clustering = DBSCAN(eps=2 * delta, min_samples=1, metric="euclidean").fit(
        U_star_pruned
    )
    labels = clustering.labels_

    new_edges = defaultdict(int)
    for i, j in edges_pruned:
        ci, cj = labels[i], labels[j]
        if ci != cj:
            edge_key = tuple(sorted((ci, cj)))
            new_edges[edge_key] += 1

    miniature_size = len(set(labels))

    return labels, dict(new_edges), miniature_size


def maxcut_bruteforce_from_edge_dict(new_edges: Dict[Tuple[int, int], int]):
    nodes = sorted({u for e in new_edges.keys() for u in e})
    if not nodes:
        return 0.0, (set(), set())
    n = len(nodes)
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    idx_to_node = {idx: node for node, idx in node_to_idx.items()}

    edges_idx = []
    for (u, v), w in new_edges.items():
        iu = node_to_idx[u]
        iv = node_to_idx[v]
        if iu == iv:
            continue
        if iu > iv:
            iu, iv = iv, iu
        edges_idx.append((iu, iv, float(w)))

    best_weight = -1.0
    best_mask = None

    for bits in range(1 << (n - 1)):
        mask = (1 << 0) | (bits << 1)
        cut_weight = 0.0
        for iu, iv, w in edges_idx:
            in_left_u = ((mask >> iu) & 1) == 1
            in_left_v = ((mask >> iv) & 1) == 1
            if in_left_u != in_left_v:
                cut_weight += w
        if cut_weight > best_weight:
            best_weight = cut_weight
            best_mask = mask

    left_set = {idx_to_node[i] for i in range(n) if ((best_mask >> i) & 1)}
    right_set = set(nodes) - left_set
    return best_weight, (left_set, right_set)


def rgm(n, d):
    """
    Generates a random Gaussian map

    Returns:

    """
    A = np.random.randn(n, d) / np.sqrt(d)
    Q, R = np.linalg.qr(A)
    return Q


def miniature_rounding(X, edges, n, delta=None, d=None):
    """
    Rounding an SDP solution to the graph soluting using miniature building

    Arguments:

    """
    lambd, U = eigh(X)
    lambd = np.maximum(lambd, 0)
    U = U @ np.diag(np.sqrt(lambd))

    # print("clear: cholesky decomposition!")

    phi = rgm(n, d)

    # print("clear: gaussian map!")

    U_star = U @ phi

    U_star_pruned, edges_pruned, surviving_vertices = prune_graph_and_embeddings(
        U, U_star, edges, delta
    )
    labels, new_edges, miniature_size = cluster_and_contract(
        U_star_pruned, edges_pruned, delta
    )
    best_weight, _ = maxcut_bruteforce_from_edge_dict(new_edges)

    return best_weight, miniature_size


# n = 15
# graphs = make_graphs(n, 100)
# ratios = []

# for g in graphs:
#     X = goemann_williamson(n, g, has_weights=False)
#     mcut_mb = miniature_rounding(X, g, n, delta=0.4, d=n - 1)
#     mcut_gt, _ = mcgt(g, n)
#     ratios.append(mcut_mb / mcut_gt)

# print(np.mean(ratios))
