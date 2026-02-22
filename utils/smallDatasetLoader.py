import torch
import os
import numpy as np

from torch_geometric.datasets import Amazon, Planetoid, Airports

def load_dataset():
    datasets = {
        'Amazon-Computers': lambda: Amazon(root='data/Amazon', name='Computers'),
        'Amazon-Photo': lambda: Amazon(root='data/Amazon', name='Photo'),
        'Cora': lambda: Planetoid(root='data/Cora', name='Cora'),
        'CiteSeer': lambda: Planetoid(root='data/CiteSeer', name='CiteSeer'),
        'Airports-Europe': lambda: Airports(root='data/Airports', name='Europe'),
    }
    return [(name, loader()) for name, loader in datasets.items()]
