import torch
import itertools
import torch.nn.functional as F
import numpy as np
import networkx as nx
import random
import matplotlib.pyplot as plt
from itertools import pairwise, combinations
from gw import *
from scipy.linalg import eigh
from tqdm import tqdm
from numba import njit
from miniature_building import miniature_rounding
from rounding import hyperplane_rounding, compute_cut_size

from torch_geometric.utils import (
    to_dense_adj,
    to_dense_batch,
    to_undirected,
)
from torch_geometric.data import Data


def hardmax(x, dim=-1):
    indices = torch.argmax(x, dim=dim, keepdim=True)
    return torch.zeros_like(x).scatter_(dim, indices, 1)


def clique_graph(num_nodes, num_cliques, p_overlap):

    gaps = np.random.dirichlet([3] * num_cliques)
    pts = np.cumsum(gaps) * num_nodes
    a = [0] + sorted(pts[:-1].astype(int)) + [num_nodes]  # split points

    cliques = [set(range(i, j)) for i, j in pairwise(a)]  # partition
    nodes = set(range(num_nodes))

    for c in cliques:
        if len(nodes - c) > 1:
            c.update(
                random.sample(sorted(nodes - c), 1)
            )  # add random nodes from other cliques
    G = nx.Graph()
    for c in cliques:
        G.add_edges_from(combinations(c, 2))
    return G


def generate_graphs(generator_func, num_graphs, **kwargs):
    if generator_func == "clique":
        return [list(clique_graph(**kwargs).edges()) for _ in range(num_graphs)]
    else:
        return [list(generator_func(**kwargs).edges()) for _ in range(num_graphs)]


def generate_gw_sols(num_nodes, graphs):
    gw_sols = []
    for g in graphs:
        X = goemann_williamson(num_nodes, g, False)
        lambd, U = eigh(X)
        lambd = np.maximum(lambd, 0)
        U = U @ np.diag(np.sqrt(lambd))
        gw_sols.append(torch.tensor(U, dtype=torch.float32))

    return gw_sols


def generate_dataset(num_nodes, graphs):
    gw_sols = generate_gw_sols(num_nodes, graphs)
    data_list = [
        Data(x=gw, edge_index=to_undirected(torch.t(torch.tensor(np.array(edge_list)))))
        for gw, edge_list in zip(gw_sols, graphs)
    ]

    return data_list, graphs, gw_sols


def brute_force_maxcut(C):
    k = C.size(0)
    best_cut = -1
    best_y = None
    for y_bits in itertools.product([-1, 1], repeat=k):
        y = torch.tensor(y_bits, dtype=torch.float)
        cut_value = 0.25 * torch.sum(C * (1 - torch.outer(y, y)))
        if cut_value > best_cut:
            best_cut = cut_value.item()
            best_y = y
    return best_cut, best_y


def brute_force_maxcut_graph(edges):
    nodes = set()
    for u, v in edges:
        nodes.add(u)
        nodes.add(v)
    nodes = list(nodes)
    n = len(nodes)

    node_index = {node: i for i, node in enumerate(nodes)}

    max_cut_value = 0
    best_partition = None

    for bits in itertools.product([0, 1], repeat=n):
        cut_value = 0
        for u, v in edges:
            if bits[node_index[u]] != bits[node_index[v]]:
                cut_value += 1

        if cut_value > max_cut_value:
            max_cut_value = cut_value
            best_partition = bits

    return max_cut_value


@njit
def maxcut_bruteforce_numba_unweighted(n, edges):
    limit = 1 << (n - 1)
    best_val = -1
    best_mask = 0

    for mask in range(limit):
        cut_val = 0
        for k in range(edges.shape[0]):
            u = edges[k, 0]
            v = edges[k, 1]
            if ((mask >> u) & 1) != ((mask >> v) & 1):
                cut_val += 1
        if cut_val > best_val:
            best_val = cut_val
            best_mask = mask

    return best_val


# def compute_constraint_original(u, batch):
#     u, _ = to_dense_batch(u, batch)
#     u = F.normalize(u, p=2, dim=-1)
#     x = torch.bmm(u, u.transpose(1, 2))
#     mat = 1 - x
#     batched_constraint = mat.sum(dim=(1, 2))
#     total_constraint = batched_constraint.mean()
#     return total_constraint


def compute_constraint_original(u, adj, batch):
    u, _ = to_dense_batch(u, batch)
    u = F.normalize(u, p=2, dim=-1)
    x = torch.bmm(u, u.transpose(1, 2))
    mat = (1 - x) * adj
    batched_constraint = mat.sum(dim=(1, 2))
    total_constraint = batched_constraint.mean()
    return total_constraint


def compute_constraint_latent(z, batch, S):
    z, _ = to_dense_batch(z, batch)
    z = F.normalize(z, p=2, dim=-1)
    x = torch.bmm(z, z.transpose(1, 2))
    mat = 1 - x
    mat = S * mat
    batched_constraint = mat.sum(dim=(1, 2))
    total_constraint = batched_constraint.mean()
    return total_constraint


def compute_angle_constraint(u, z, batch):
    u, _ = to_dense_batch(u, batch)
    u = F.normalize(u, p=2, dim=-1)
    z, _ = to_dense_batch(z, batch)
    z = F.normalize(z, p=2, dim=-1)

    V = torch.bmm(u, u.transpose(1, 2))
    V_star = torch.bmm(z, z.transpose(1, 2))

    mat = torch.abs(V - V_star)
    batched_constraint = mat.sum(dim=(1, 2))
    total_constraint = batched_constraint.mean()
    return total_constraint


def train_models(
    vae,
    cluster_net,
    data_loader,
    optimiser_vae,
    optimiser_cluster,
    lambda_constraint,
    lambda_angle,
    delta=0.1,
    num_epochs=500,
):
    vae.train()
    cluster_net.train()

    training_history = {
        "training_loss": [],
        "constraint_gap": [],
        "cluster_loss": [],
        "angle_loss": [],
    }

    for epoch in tqdm(range(num_epochs), desc="Training"):
        epoch_loss = 0
        epoch_gap = 0
        epoch_angle = 0
        epoch_cluster = 0

        for data in data_loader:
            _, z = vae(data.x, data.edge_index)

            recon_loss = vae.recon_loss(z, data.edge_index)
            kl_loss = 1 / z.size(0) * vae.kl_loss()

            adj = to_dense_adj(data.edge_index, data.batch)
            S, cluster_loss = cluster_net(z, data.edge_index, data.batch)

            active = S.sum(dim=1) != 0
            column_mask = active.unsqueeze(1)
            S_masked = S * column_mask
            S_T = S_masked.transpose(1, 2)
            tmp = torch.bmm(S_T, adj)
            w_mat = torch.bmm(tmp, S_masked)

            # constraint_original = compute_constraint_original(data.x, data.batch)
            constraint_original = compute_constraint_original(data.x, adj, data.batch)
            constraint_latent = compute_constraint_latent(z, data.batch, w_mat)

            # constraint_loss = torch.relu(constraint_latent - constraint_original)
            constraint_loss = torch.abs(constraint_latent - constraint_original)

            angle_constraint = compute_angle_constraint(data.x, z, data.batch)
            angle_loss = torch.relu(angle_constraint - delta)

            total_loss = (
                recon_loss
                + kl_loss
                + cluster_loss
                + lambda_constraint * constraint_loss
                + lambda_angle * angle_loss
            )

            total_loss.backward()

            optimiser_vae.step()
            optimiser_vae.zero_grad()

            optimiser_cluster.step()
            optimiser_cluster.zero_grad()

            epoch_loss += total_loss.item()
            epoch_gap += constraint_loss.item()
            epoch_angle += angle_loss.item()
            epoch_cluster += cluster_loss.item()

        training_history["training_loss"].append(epoch_loss / len(data_loader))
        training_history["constraint_gap"].append(epoch_gap / len(data_loader))
        training_history["cluster_loss"].append(epoch_cluster / len(data_loader))
        training_history["angle_loss"].append(epoch_angle / len(data_loader))

    return training_history


def test_models(vae, cluster_net, test_data_loader, test_graphs, num_nodes=None):
    vae.eval()
    cluster_net.eval()

    ratios = []
    miniature_sizes = []
    miniature_sizes_baseline = []
    ratios_mb_baseline = []
    ratios_hyperplane_baseline = []

    with torch.no_grad():
        for i, data in tqdm(enumerate(test_data_loader), desc="Testing"):
            # print("start network")
            _, z = vae(data.x, data.edge_index)

            adj = to_dense_adj(data.edge_index, data.batch)
            S, _ = cluster_net(z, data.edge_index, data.batch)
            # print("finish network")

            adj = adj[0]
            S_clone = S.clone()
            S_clone = S_clone[0]
            S_clone = hardmax(S_clone, dim=1)
            active = S_clone.sum(dim=0) != 0
            S_active = S_clone[:, active]
            C = S_active.T @ adj @ S_active
            miniature_sizes.append(C.shape[0])

            mcut, _ = brute_force_maxcut(C)

            edges = np.array(test_graphs[i], dtype=np.int64)  # shape (m, 2)
            mcut_gt = maxcut_bruteforce_numba_unweighted(num_nodes, edges)

            Xgw = goemann_williamson(num_nodes, edges, has_weights=False)

            mcut_mb_baseline, mb_miniature_size = miniature_rounding(
                Xgw, edges, num_nodes, delta=0.4, d=num_nodes - 1
            )
            miniature_sizes_baseline.append(mb_miniature_size)

            partition = hyperplane_rounding(num_nodes, Xgw)
            mcut_hyperplane = compute_cut_size(edges, partition)

            ratios.append(mcut / mcut_gt)
            ratios_mb_baseline.append(mcut_mb_baseline / mcut_gt)
            ratios_hyperplane_baseline.append(mcut_hyperplane / mcut_gt)

    return (
        ratios,
        ratios_mb_baseline,
        ratios_hyperplane_baseline,
        miniature_sizes,
        miniature_sizes_baseline,
    )


# G = clique_graph(50, 4, 0.1)
# nx.draw(G)
# plt.show()
