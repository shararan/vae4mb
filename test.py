import torch
import numpy as np
import random

seed = 420
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

import networkx as nx
import torch.nn as nn
import argparse
from tqdm import tqdm
from gw import *
from utils_vae import *
from nets import *
from torch_geometric.loader import DataLoader


parser = argparse.ArgumentParser("Dataset Generation")

parser.add_argument("--generator_func", type=str, default="erdos_renyi")
parser.add_argument("--num_nodes", type=int, default=15, help="number of graph nodes")
parser.add_argument("--num_graphs", type=int, default=10000, help="number of graphs")
parser.add_argument(
    "--p", type=float, default=0.5, help="edge drop probability (erdos-renyi)"
)
parser.add_argument("--d", type=int, default=4, help="node degree (random regular)")
parser.add_argument(
    "--k", type=int, default=2, help="number of neighbours (watts-strogatz)"
)
parser.add_argument(
    "--beta", type=float, default=0.3, help="rewire probability (watts-strogatz)"
)
parser.add_argument(
    "--m", type=int, default=3, help="edges per new node (barabasi-albert)"
)
parser.add_argument(
    "--num_cliques", type=int, default=4, help="number of cliques (clique graphs)"
)
parser.add_argument(
    "--p_overlap",
    type=float,
    default=0.1,
    help="probability of clique overlap (clique graphs)",
)

params = parser.parse_args()

num_nodes = params.num_nodes
latent_dim = num_nodes - 1

if params.generator_func == "erdos_renyi":
    graphs = generate_graphs(
        nx.erdos_renyi_graph, params.num_graphs, n=params.num_nodes, p=params.p
    )
elif params.generator_func == "random_regular":
    graphs = generate_graphs(
        nx.random_regular_graph, params.num_graphs, n=params.num_nodes, d=params.d
    )
elif params.generator_func == "watts_strogatz":
    graphs = generate_graphs(
        nx.watts_strogatz_graph,
        params.num_graphs,
        n=params.num_nodes,
        k=params.k,
        p=params.beta,
    )
elif params.generator_func == "barabasi_albert":
    graphs = generate_graphs(
        nx.barabasi_albert_graph, params.num_graphs, n=params.num_nodes, m=params.m
    )
elif params.generator_func == "clique":
    graphs = generate_graphs(
        "clique",
        params.num_graphs,
        num_nodes=params.num_nodes,
        num_cliques=params.num_cliques,
        p_overlap=params.p_overlap,
    )

data_list, graphs, gw_sols = generate_dataset(params.num_nodes, graphs)

data_loader = DataLoader(data_list, batch_size=1)

vae = GraphVAE(
    in_channels=num_nodes,
    hidden_channels=3 * num_nodes // 2,
    out_channels=latent_dim,
)

cluster_net = GraphClusteringNet(
    num_nodes=num_nodes, in_channels=latent_dim, out_channels=num_nodes
)

vae.load_state_dict(
    torch.load(f"models/{params.generator_func}_n={params.num_nodes}_vae.pth")
)
cluster_net.load_state_dict(
    torch.load(f"models/{params.generator_func}_n={params.num_nodes}_cluster_net.pth")
)

(
    ratios,
    ratios_mb_baseline,
    ratios_hyperplane,
    miniature_sizes,
    miniature_sizes_baseline,
) = test_models(vae, cluster_net, data_loader, graphs, params.num_nodes)

print(f"method used: {params.generator_func} with n = {params.num_nodes}")

print(
    f"mean median for hyperplane: {np.mean(ratios_hyperplane)} and {np.median(ratios_hyperplane)}"
)
print(
    f"mean median for Miniature Building:{np.mean(ratios_mb_baseline)} and {np.median(ratios_mb_baseline)}"
)
print(f"mean median for VGAE-MB: {np.mean(ratios)} and {np.median(ratios)}")

print(
    f"mean miniature size (baseline vs VGAE-MB) is {np.mean(miniature_sizes_baseline), np.mean(miniature_sizes)} nodes"
)

print("\n")
