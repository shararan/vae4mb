import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import argparse
import pickle
from tqdm import tqdm
from gw import *
from utils_vae import *
from nets import *
from matplotlib import pyplot as plt

from torch_geometric.nn.models import InnerProductDecoder, VGAE
from torch_geometric.nn.conv import GCNConv
from torch_geometric.nn import DMoNPooling
from torch_geometric.utils import (
    to_dense_adj,
    to_dense_batch,
)
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

parser = argparse.ArgumentParser("Dataset Generation")

parser.add_argument("--generator_func", type=str, default="erdos_renyi")
parser.add_argument("--num_nodes", type=int, default=15, help="number of graph nodes")
parser.add_argument("--lambda_constraint", type=float, default=0.001)
parser.add_argument("--lambda_angle", type=float, default=0.01)
parser.add_argument("--delta", type=float, default=0.1)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--batch_size", type=int, default=512)


params = parser.parse_args()

num_nodes = params.num_nodes
print(f"num nodes: {num_nodes}, method: {params.generator_func}")
latent_dim = num_nodes - 1
lambda_constraint = params.lambda_constraint
lambda_angle = params.lambda_angle
delta = params.delta

# train_data_list = torch.load("train_data.pt", weights_only=False)
train_data_list = torch.load(
    f"data/{params.generator_func}_n={params.num_nodes}_train_data.pt",
    weights_only=False,
)
data_loader = DataLoader(train_data_list, batch_size=params.batch_size)

vae = GraphVAE(
    in_channels=num_nodes,
    hidden_channels=3 * num_nodes // 2,
    out_channels=latent_dim,
)

cluster_net = GraphClusteringNet(
    num_nodes=num_nodes, in_channels=latent_dim, out_channels=num_nodes
)

vae.train()
cluster_net.train()

optimiser_vae = torch.optim.Adam(vae.parameters(), lr=params.lr)
optimiser_cluster = torch.optim.Adam(cluster_net.parameters(), lr=params.lr)

training_history = train_models(
    vae,
    cluster_net,
    data_loader,
    optimiser_vae,
    optimiser_cluster,
    lambda_constraint,
    lambda_angle,
    delta=0.1,
    num_epochs=500,
)

with open(
    f"training_curves/{params.generator_func}_n={params.num_nodes}.pkl", "wb"
) as f:
    pickle.dump(training_history, f)

torch.save(
    vae.state_dict(), f"models/{params.generator_func}_n={params.num_nodes}_vae.pth"
)
torch.save(
    cluster_net.state_dict(),
    f"models/{params.generator_func}_n={params.num_nodes}_cluster_net.pth",
)


# fig, axes = plt.subplots(2, 1, figsize=(6, 6), sharex=True)

# axes[0].plot(training_history["training_loss"], label="x values", color="blue")
# # axes[0].set_ylabel("X Value")
# axes[0].legend()

# # Second subplot
# axes[1].plot(training_history["constraint_gap"], label="y values", color="orange")
# # axes[1].set_xlabel("Index")
# # axes[1].set_ylabel("Y Value")
# axes[1].legend()

# plt.tight_layout()
# plt.show()
