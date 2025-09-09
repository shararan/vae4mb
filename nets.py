import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from gw import *
from utils_vae import *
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


class GCNEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GCNEncoder, self).__init__()
        self.gcn_enc = GCNConv(in_channels, hidden_channels)
        self.gcn_mu = GCNConv(hidden_channels, out_channels)
        self.gcn_logvar = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = F.relu(self.gcn_enc(x, edge_index))
        mu = self.gcn_mu(x, edge_index)
        logvar = self.gcn_logvar(x, edge_index)
        return mu, logvar


class GraphVAE(VGAE):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GraphVAE, self).__init__(
            encoder=GCNEncoder(in_channels, hidden_channels, out_channels),
            decoder=InnerProductDecoder(),
        )

    def forward(self, x, edge_index):
        z = self.encode(x, edge_index)
        adj_pred = self.decoder.forward_all(z)
        return adj_pred, z


# class GraphClusteringNet(nn.Module):
#     def __init__(self, num_nodes, in_channels, out_channels, hidden_channels=32):
#         super().__init__()

#         self.conv1 = GCNConv(in_channels, hidden_channels)
#         self.pool1 = DMoNPooling([hidden_channels, hidden_channels], num_nodes)

#     def forward(self, x, edge_index, batch):
#         x = self.conv1(x, edge_index).relu()

#         x, mask = to_dense_batch(x, batch)
#         adj_orig = to_dense_adj(edge_index, batch)

#         w, x, adj, sp1, o1, c1 = self.pool1(x, adj_orig, mask)

#         return F.log_softmax(w, dim=-1), sp1 + o1 + c1


class GraphClusteringNet(nn.Module):
    def __init__(self, num_nodes, in_channels, out_channels, hidden_channels=32):
        super().__init__()

        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.pool1 = DMoNPooling([hidden_channels, hidden_channels], num_nodes)

    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index).relu()

        x, mask = to_dense_batch(x, batch)
        adj_orig = to_dense_adj(edge_index, batch)

        w, x, adj, sp1, o1, c1 = self.pool1(x, adj_orig, mask)

        return w, sp1 + o1 + c1
