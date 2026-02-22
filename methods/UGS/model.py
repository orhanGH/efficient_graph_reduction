import torch
from torch import nn
from .utils_ugs.torch_nn import norm_layer
from .utils_ugs.torch_vertex import GENConv
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import logging

class DeeperGCN(torch.nn.Module):
    def __init__(self, args, device=None):
        super(DeeperGCN, self).__init__()
        # Set device for model (defaults to cuda if available)
        self.device = device

        self.edge_num = args.edge_num
        self.num_layers = args.num_layers
        self.dropout = args.dropout
        self.block = args.block
        self.checkpoint_grad = False

        in_channels = args.in_channels
        out_channels = args.out_channels
        hidden_channels = args.hidden_channels
        num_tasks = args.num_tasks
        conv = args.conv
        aggr = args.gcn_aggr

        t = args.t
        self.learn_t = args.learn_t
        p = args.p
        self.learn_p = args.learn_p
        y = args.y
        self.learn_y = args.learn_y

        self.msg_norm = args.msg_norm
        learn_msg_scale = args.learn_msg_scale

        norm = args.norm
        mlp_layers = args.mlp_layers

        if aggr in ['softmax_sg', 'softmax', 'power'] and self.num_layers > 7:
            self.checkpoint_grad = True
            self.ckp_k = self.num_layers // 2

        self.gcns = torch.nn.ModuleList()
        self.norms = torch.nn.ModuleList()

        self.node_features_encoder = torch.nn.Linear(in_channels, hidden_channels).to(self.device)
        self.node_pred_linear = torch.nn.Linear(hidden_channels, num_tasks).to(self.device)

        # Move parameters to the correct device
        self.edge_mask1_train = nn.Parameter(torch.ones(self.edge_num, 1, device=self.device), requires_grad=True)
        self.edge_mask2_fixed = nn.Parameter(torch.ones(self.edge_num, 1, device=self.device), requires_grad=False)

        for layer in range(self.num_layers):
            if conv == 'gen':
                gcn = GENConv(
                    in_dim=hidden_channels,
                    emb_dim=hidden_channels,
                    aggr=aggr,
                    t=t, learn_t=self.learn_t,
                    p=p, learn_p=self.learn_p,
                    msg_norm=self.msg_norm, learn_msg_scale=learn_msg_scale,
                    norm=norm
                ).to(self.device)
            else:
                raise Exception('Unknown Conv Type')

            self.gcns.append(gcn)
            self.norms.append(norm_layer(norm, hidden_channels).to(self.device))

    def forward(self, x, edge_index):
        # Move input data to the model's device
        x = x.to(self.device)
        edge_index = edge_index.to(self.device)

        h = self.node_features_encoder(x)
        if self.block == 'res+':
            h = self.gcns[0](h, self.edge_mask1_train, self.edge_mask2_fixed, edge_index)
            if self.checkpoint_grad:
                for layer in range(1, self.num_layers):
                    h1 = self.norms[layer - 1](h)
                    h2 = F.relu(h1)
                    h2 = F.dropout(h2, p=self.dropout, training=self.training)
                    if layer % self.ckp_k != 0:
                        res = checkpoint(self.gcns[layer], h2, self.edge_mask1_train, self.edge_mask2_fixed, edge_index)
                        h = res + h
                    else:
                        h = self.gcns[layer](h2, self.edge_mask1_train, self.edge_mask2_fixed, edge_index) + h
            else:
                for layer in range(1, self.num_layers):
                    h1 = self.norms[layer - 1](h)
                    h2 = F.relu(h1)
                    h2 = F.dropout(h2, p=self.dropout, training=self.training)
                    h = self.gcns[layer](h2, self.edge_mask1_train, self.edge_mask2_fixed, edge_index) + h

            h = F.relu(self.norms[self.num_layers - 1](h))
            h = F.dropout(h, p=self.dropout, training=self.training)

        elif self.block == 'res':
            h = F.relu(self.norms[0](self.gcns[0](h, edge_index)))
            h = F.dropout(h, p=self.dropout, training=self.training)

            for layer in range(1, self.num_layers):
                h1 = self.gcns[layer](h, edge_index)
                h2 = self.norms[layer](h1)
                h = F.relu(h2) + h
                h = F.dropout(h, p=self.dropout, training=self.training)

        elif self.block == 'dense':
            raise NotImplementedError('To be implemented')

        elif self.block == 'plain':
            h = F.relu(self.norms[0](self.gcns[0](h, edge_index)))
            h = F.dropout(h, p=self.dropout, training=self.training)

            for layer in range(1, self.num_layers):
                h1 = self.gcns[layer](h, edge_index)
                h2 = self.norms[layer](h1)
                h = F.relu(h2)
                h = F.dropout(h, p=self.dropout, training=self.training)
        else:
            raise Exception('Unknown block Type')

        h = self.node_pred_linear(h)
        return torch.log_softmax(h, dim=-1)

    def print_params(self, epoch=None, final=False):
        if self.learn_t:
            ts = []
            for gcn in self.gcns:
                ts.append(gcn.t.item())
            if final:
                print('Final t {}'.format(ts))
            else:
                logging.info('Epoch {}, t {}'.format(epoch, ts))

        if self.learn_p:
            ps = []
            for gcn in self.gcns:
                ps.append(gcn.p.item())
            if final:
                print('Final p {}'.format(ps))
            else:
                logging.info('Epoch {}, p {}'.format(epoch, ps))

        if self.learn_y:
            ys = []
            for gcn in self.gcns:
                ys.append(gcn.sigmoid_y.item())
            if final:
                print('Final sigmoid(y) {}'.format(ys))
            else:
                logging.info('Epoch {}, sigmoid(y) {}'.format(epoch, ys))

        if self.msg_norm:
            ss = []
            for gcn in self.gcns:
                ss.append(gcn.msg_norm.msg_scale.item())
            if final:
                print('Final s {}'.format(ss))
            else:
                logging.info('Epoch {}, s {}'.format(epoch, ss))
