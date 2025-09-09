import networkx as nx
import torch
import itertools
import argparse
import torch.nn.functional as F
import numpy as np
from gw import *
from scipy.linalg import eigh
from tqdm import tqdm
from utils_vae import generate_graphs, generate_dataset

from torch_geometric.utils import (
    to_dense_adj,
    to_dense_batch,
    to_undirected,
)
from torch_geometric.data import Data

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

print(f"Started: {params.generator_func}")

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
torch.save(
    data_list, f"data/{params.generator_func}_n={params.num_nodes}_train_data.pt"
)

print(f"Finished!")
