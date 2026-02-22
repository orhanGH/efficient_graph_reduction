import torch.nn as nn
import torch.nn.functional as F
import math
import torch
import torch.optim as optim
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
from itertools import product
import numpy as np

class PGE(nn.Module):

    def __init__(self, nfeat, nnodes, device, args, k=16):
        super().__init__()
        self.nnodes = nnodes
        self.k = k                                    # max edges per node
        # **only** learn a low‐rank embedding U∈R^{n×r} and V∈R^{n×r}
        r = args.embedding_rank if hasattr(args, 'embedding_rank') else 32
        self.U = Parameter(torch.randn(nnodes, r, device=device))
        self.V = Parameter(torch.randn(nnodes, r, device=device))

    def forward(self, features):
        # compute a sparse top‐k adjacency via similarity in embedding space
        # (we avoid ever forming the full nn×nn matrix)
        # 1) compute similarity scores: [n×r] @ [r×n] → [n×n] BUT in chunks
        # 2) for each node i, keep top‐k scores
        device = self.U.device
        # we'll do it in minibatches of 1000 nodes at a time to save mem
        rows = []
        cols = []
        vals = []
        batch = 512
        k = min(self.k, self.nnodes)  # ensure k is not larger than nnodes
        for i0 in range(0, self.nnodes, batch):
            i1 = min(self.nnodes, i0+batch)
            # compute partial scores: (i0:i1) × all
            S = torch.matmul(self.U[i0:i1], self.V.T)   # [B×n]
            # for each row pick top‐k
            topk_vals, topk_idx = S.topk(k, dim=1)
            bi = torch.arange(i0, i1, device=device).unsqueeze(1).repeat(1, k)
            rows.append(bi.flatten())
            cols.append(topk_idx.flatten())
            vals.append(topk_vals.flatten().sigmoid())  # map to (0,1)
        rows = torch.cat(rows)
        cols = torch.cat(cols)
        vals = torch.cat(vals)
        # assemble a sparse adjacency:
        edge_index = torch.stack([rows, cols], dim=0)
        return edge_index, vals

    def inference(self, features):
        # at the end you may want a dense or sparse version:
        ei, ew = self.forward(features)
        # build dense for downstream if you really need it:
        A = torch.zeros(self.nnodes, self.nnodes, device=self.U.device)
        A[ei[0], ei[1]] = ew
        return A

    def reset_parameters(self):
        def weight_reset(m):
            if isinstance(m, nn.Linear):
                m.reset_parameters()
            if isinstance(m, nn.BatchNorm1d):
                m.reset_parameters()
        self.apply(weight_reset)
