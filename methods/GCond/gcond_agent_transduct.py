import os, sys
import torch
import torch.nn.functional as F
from torch.nn import Parameter
from .utils import match_loss, regularization
import deeprobust.graph.utils as utils
from .parametrized_adj import PGE  # ensure this class is available
from torch_geometric.nn import GCNConv
import numpy as np
from deeprobust.graph.utils import normalize_adj_tensor


class GCond:
    def __init__(self, data, args, device='cpu', model_fn=None):
        self.data = data
        self.args = args
        self.device = device
        n = int(data.feat_train.shape[0] * args.reduction_rate)
        d = data.feat_train.shape[1]
        self.nnodes_syn = n
        self.feat_syn = Parameter(torch.randn(n, d, device=device))
        self.pge = PGE(nfeat=d, nnodes=n, device=device, args=args).to(device)
        self.labels_syn = torch.LongTensor(self._gen_labels()).to(device)
        self.opt_feat = torch.optim.Adam([self.feat_syn], lr=args.lr_feat)
        self.opt_pge  = torch.optim.Adam(self.pge.parameters(), lr=args.lr_adj)
        self.model_fn = model_fn

    def _gen_labels(self):
        from collections import Counter
        counter = Counter(self.data.labels_train)
        labels = []
        for cls, cnt in counter.items():
            k = max(int(cnt * self.args.reduction_rate), 1)
            labels += [cls] * k
        labels = labels[:self.nnodes_syn]
        if len(labels) < self.nnodes_syn:
            labels += labels[:self.nnodes_syn - len(labels)]
        return labels

    def condense(self):
        device = self.device
        feat_full = torch.tensor(self.data.feat_full, dtype=torch.float).to(device)
        lab_full  = torch.tensor(self.data.labels_full, dtype=torch.long).to(device)
        train_idx = torch.tensor(self.data.idx_train, dtype=torch.long).to(device)
        adj_csr = self.data.adj_full.tocoo()
        i = torch.tensor([adj_csr.row, adj_csr.col], dtype=torch.long, device=device)
        v = torch.tensor(adj_csr.data, dtype=torch.float, device=device)
        adj_full_sp = torch.sparse_coo_tensor(i, v, (adj_csr.shape[0], adj_csr.shape[1])).coalesce()
        adj_norm = normalize_adj_tensor(adj_full_sp, sparse=True)
        ei_full, ew_full = adj_norm._indices(), adj_norm._values()
        subset_feat, _ = self.get_sub_adj_feat(feat_full)
        with torch.no_grad():
            self.feat_syn.copy_(subset_feat)
        for epoch in range(self.args.epochs):
            if epoch % 10 == 0:
                print(f"GCond epoch {epoch}/{self.args.epochs}")
            model = self.model_fn().to(device)
            params = list(model.parameters())
            # Real graph gradients
            model.train()
            out_real = model.forward(feat_full, ei_full, ew_full)
            loss_real = F.nll_loss(out_real[train_idx], lab_full[train_idx])
            grads_real = torch.autograd.grad(loss_real, params)
            # Synthetic graph gradients
            ei_syn, ew_syn = self.pge(self.feat_syn)
            model.train()
            out_syn = model.forward(self.feat_syn, ei_syn, ew_syn)
            loss_syn = F.nll_loss(out_syn, self.labels_syn)
            grads_syn = torch.autograd.grad(loss_syn, params, create_graph=True)
            loss = match_loss(grads_syn, grads_real, self.args, device=device)
            if self.args.alpha > 0:
                adj_dense = self.pge.inference(self.feat_syn).detach()
                loss = loss + self.args.alpha * regularization(adj_dense, self.feat_syn)
            self.opt_feat.zero_grad()
            self.opt_pge.zero_grad()
            loss.backward()
            if epoch % 50 < 10:
                self.opt_pge.step()
            else:
                self.opt_feat.step()
        ei_syn, ew_syn = self.pge(self.feat_syn)
        return ei_syn, ew_syn, self.feat_syn.detach(), self.labels_syn

    def get_sub_adj_feat(self, features):
        idx = torch.randperm(features.size(0))[:self.nnodes_syn]
        return features[idx], None