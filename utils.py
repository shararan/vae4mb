import cvxpy as cp
import numpy as np
import networkx as nx
import collections
from itertools import combinations, product

# from numba import jit
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import pairwise_distances

# import matplotlib.pyplot as plt


def generate_adj_list(edges):
    """
    Constructs adjacency list representation of a graph

    Returns:

    """
    adj_list = collections.defaultdict(set)
    for u, v, _ in edges:
        adj_list[u].add(v)
        adj_list[v].add(u)

    return adj_list


def random_gaussian_map(n, d):
    """
    Generates a random Gaussian map

    Returns:

    """
    A = np.random.randn(n, d) / np.sqrt(d)
    Q, R = np.linalg.qr(A)
    return Q


def remove_failed_edges(U, U_star, edges, delta=None):
    """
    Checks which edges fail to meet the consistency criteria.
    Outputs the edges that pass the criteria.

    Returns:

    """
    failed = []
    for i, j, w in edges:
        if (
            np.abs(np.dot(U[i], U[j]) - np.dot(U_star[i], U_star[j])) > delta
            or not (1 - delta <= np.linalg.norm(U_star[i]) <= 1 + delta)
            or not (1 - delta <= np.linalg.norm(U_star[j]) <= 1 + delta)
        ):
            failed.append((i, j, w))

    remaining_edges = list(set(edges) - set(failed))
    remaining_vertices = {x for e in remaining_edges for x in e}
    remaining_adj_list = generate_adj_list(remaining_edges)
    remaining_U_star = U_star[list(remaining_vertices)]
    # print("remaining vertices", remaining_vertices)
    # print("remaining edges ", remaining_edges)

    return remaining_edges, remaining_vertices, remaining_adj_list, remaining_U_star


# @jit(nopython=True)
def generate_dense_set(delta, d):
    """
    Generates a delta-dense subset of the unit sphere

    Returns:

    """

    max_points = int(pow(3 / delta, d))

    samples = np.random.randn(max_points, d)
    samples = np.array([v / np.linalg.norm(v) for v in samples])

    N = []
    for point in samples:
        if np.all([np.linalg.norm(point - p) >= delta for p in N]):
            N.append(point)

    N = np.array(N)

    return N


def clustering_vectors(U_star, delta):
    """
    Replacement for the discretisation step

    Returns:

    """
    # np.set_printoptions(linedwidth=np.inf, threshold=np.inf, precision=4, suppress=True)
    # print(U_star)
    # print("paired distance matrix:\n ", pairwise_distances(U_star, U_star))

    clustering = DBSCAN(eps=2 * delta, min_samples=1, metric="euclidean")

    # print(U_star.shape)

    labels = clustering.fit_predict(U_star)

    # print(labels)
    # print(U_star.shape)

    clusters = collections.defaultdict(list)
    for idx, label in enumerate(labels):
        clusters[int(label)].append(idx)

    return clusters

    # # Convert to list of numpy arrays if needed
    # clustered_vectors = [np.array(group) for group in clusters.values()]

    # print(clustered_vectors)


def discretise_vectors(U_star, dense_set, delta, remaining_vertices):
    """
    Discretises the vectors obtained from the random linear map.

    Returns:

    """
    folded_graph = collections.defaultdict(list)
    print("remaining vertices ", remaining_vertices)

    for i in remaining_vertices:
        index = int(np.argmin(np.linalg.norm(U_star[i] - dense_set, axis=1)))
        folded_graph[index].append(i)

    return folded_graph


def weight_of_edge_between_two_cliques(c1, c2, remaining_adj_list):
    """
    Compares two cliques to find the weight of edge passing through them

    Returns:
    """
    weight = 0

    for v1, v2 in product(c1, c2):
        if v1 in remaining_adj_list[v2]:
            weight += 1
    return weight


def construct_weighted_graph(folded_graph, remaining_adj_list):
    """
    Constructs the weighted graph from the cliques

    Returns:
    """
    graph_w_weights = collections.defaultdict(list)
    edges_w_weights = []

    for (key1, clique1), (key2, clique2) in combinations(folded_graph.items(), 2):
        weight = weight_of_edge_between_two_cliques(
            clique1, clique2, remaining_adj_list
        )
        if weight > 0:
            graph_w_weights[key1].append((key2, weight))
            graph_w_weights[key2].append((key1, weight))
            edges_w_weights.append((key1, key2, weight))

    return graph_w_weights, edges_w_weights


def max_cut_brute_force(edges_w_weights):
    """
    Returns the maximum cut size on a graph

    Returns:
    """
    nodes = set()
    for u, v, _ in edges_w_weights:
        nodes.add(u)
        nodes.add(v)
    nodes = list(nodes)
    n = len(nodes)

    node_index = {node: i for i, node in enumerate(nodes)}

    max_cut_value = 0
    best_partition = None

    for bits in product([0, 1], repeat=n):
        cut_value = 0
        for u, v, w in edges_w_weights:
            if bits[node_index[u]] != bits[node_index[v]]:
                cut_value += w

        if cut_value > max_cut_value:
            max_cut_value = cut_value
            best_partition = bits

    return max_cut_value
