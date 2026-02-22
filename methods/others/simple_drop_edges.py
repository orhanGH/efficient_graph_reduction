from torch_geometric.utils import dropout_adj
import torch

def drop_edges(data, edge_weight=None, sparsification_rate=0.5):
    return dropout_adj(data.edge_index, p=sparsification_rate, force_undirected=True, num_nodes=data.num_nodes, training=True)
