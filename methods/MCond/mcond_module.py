import torch
import torch.nn.functional as F
from torch.nn import Parameter
import deeprobust.graph.utils as utils
from ..GCond.gcond_agent_transduct import GCond
from ..GCond.utils import match_loss, regularization
from ..GCond.parametrized_adj import PGE
from utils.model import GCN
import numpy as np
from collections import Counter


class MCond:
    """
    Mapping-aware Graph Condensation (inductive)
    Learns synthetic graph (A', X') and mapping matrix M.
    At inference: original features are mapped via M @ X_syn.
    """
    def __init__(self, data, args, device='cuda'):
        self.data = data
        self.args = args
        self.device = device

        # Number of synthetic nodes (as in GCond)
        self.n_syn = int(data.feat_train.shape[0] * args.reduction_rate)
        self.d = data.feat_train.shape[1]

        # Synthetic node features and synthetic labels
        self.feat_syn = Parameter(torch.randn(self.n_syn, self.d, device=device))
        self.labels_syn = self._init_labels(data)

        # Synthetic adjacency generator
        self.pge = PGE(nfeat=self.d, nnodes=self.n_syn, device=device, args=args).to(device)

        # Mapping logits (N_real x N_synthetic)
        N = data.feat_full.shape[0]
        self.M_logit = Parameter(torch.randn(N, self.n_syn, device=device))

        # Optimizers
        self.opt_feat = torch.optim.Adam([self.feat_syn], lr=args.lr_feat)
        self.opt_pge  = torch.optim.Adam(self.pge.parameters(), lr=args.lr_adj)
        self.opt_map  = torch.optim.Adam([self.M_logit], lr=args.lr_map)

    def _init_labels(self, data):
        counter = Counter(data.labels_train)
        n_syn = self.n_syn
        labels = []
        total = 0
        for cls, cnt in counter.items():
            k = max(int(cnt * self.args.reduction_rate), 1)
            labels += [cls] * k
            total += k
        # If we have too many, cut:
        labels = labels[:n_syn]
        # If we have too few, pad with random classes (or repeat from the beginning)
        while len(labels) < n_syn:
            labels.append(np.random.choice(list(counter.keys())))
        return torch.LongTensor(labels).to(self.device)

    def condense(self):
        data = self.data

        # Prepare full tensors (as in GCond)
        feat_full, adj_full, lab_full = utils.to_tensor(
            data.feat_full, data.adj_full, data.labels_full, device=self.device)
        adj_full_norm = utils.normalize_adj_tensor(adj_full, sparse=True)
        ei_full, ew_full = adj_full_norm._indices(), adj_full_norm._values()

        # Outer and inner loops (like GCond; you can adjust)
        outer, inner = 1, 1  # You may want to set these properly as per your setup
        for epoch in range(self.args.epochs + 1):
            # 1. Fresh GCN on each step
            model = GCN(
                input_channels = self.d,
                hidden_channels= self.args.hidden,
                out_channels   = data.nclass,
            ).to(self.device)
            params = list(model.parameters())

            # 2. Real gradient
            model.train()
            out_real = model.forward_with_edge_weight(feat_full, ei_full, ew_full)
            loss_real = F.nll_loss(out_real[data.idx_train], lab_full[data.idx_train])
            grads_real = [g.detach() for g in torch.autograd.grad(loss_real, params)]

            # 3. Synthetic adjacency (via PGE)
            ei_syn, ew_syn = self.pge(self.feat_syn)
            ei_syn = ei_syn.detach()
            ew_syn = ew_syn.detach()

            # 4. Synthetic gradient
            model.train()
            out_syn = model.forward_with_edge_weight(self.feat_syn, ei_syn, ew_syn)
            loss_syn = F.nll_loss(out_syn, self.labels_syn)
            grads_syn = torch.autograd.grad(loss_syn, params, create_graph=True)

            # 5. Gradient matching loss
            loss_gm = match_loss(grads_syn, grads_real, self.args, device=self.device)

            # 6. Mapping regularization (sum of each row should be 1)
            M = torch.softmax(self.M_logit, dim=1)
            loss_map = self.args.beta * ((M.sum(dim=1) - 1)**2).mean()

            # 7. (Optional) Regularize adjacency or features as in GCond
            loss = loss_gm + loss_map
            if hasattr(self.args, 'alpha') and self.args.alpha > 0:
                adj_syn_dense = self.pge.inference(self.feat_syn)
                loss += self.args.alpha * regularization(adj_syn_dense, self.feat_syn)

            # 8. Step different optimizers alternately (as in your code)
            self.opt_feat.zero_grad(); self.opt_pge.zero_grad(); self.opt_map.zero_grad()
            loss.backward()
            if epoch % 3 == 0:
                self.opt_map.step()
            elif epoch % 2 == 0:
                self.opt_pge.step()
            else:
                self.opt_feat.step()

        # Final outputs: get normalized mapping and adjacency
        with torch.no_grad():
            adj_final = self.pge.inference(self.feat_syn)  # Dense adjacency (for visualization/inference)
            M = torch.softmax(self.M_logit, dim=1)

        mapping = {j: (M[:, j] > (1/self.n_syn)).nonzero(as_tuple=False).flatten().cpu().tolist()
                   for j in range(self.n_syn)}
        # Optionally, return M directly for downstream inference
        return adj_final, self.feat_syn.detach(), self.labels_syn, mapping, M

    def inference_map(self, orig_feat):
        """Inductive step: map original features to synthetic node space."""
        M = torch.softmax(self.M_logit, dim=1)
        return M @ self.feat_syn


