import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class GCN(nn.Module):
    def __init__(self, hidden_channels, input_channels, out_channels,
                 dropout=0.5, norm='layernorm'):
        super().__init__()
        self.conv1 = GCNConv(input_channels, hidden_channels, cached=False)

        if norm == 'layernorm':
            self.norm1 = nn.LayerNorm(hidden_channels, elementwise_affine=False)
        elif norm == 'batchnorm':
            self.norm1 = nn.BatchNorm1d(hidden_channels)
        else:
            self.norm1 = nn.Identity()

        self.drop  = nn.Dropout(dropout)
        self.conv2 = GCNConv(hidden_channels, out_channels, cached=False)

    def forward(self, x, edge_index, edge_weight=None):
        x = self.conv1(x, edge_index, edge_weight=edge_weight)
        x = self.norm1(x)
        x = F.relu(x, inplace=False)  
        x = self.drop(x)
        x = self.conv2(x, edge_index, edge_weight=edge_weight)
        return x
