import networkx as nx
import random
import numpy as np
import copy
import torch
import time

from torch_geometric.utils import to_networkx, from_networkx
from torch_geometric.data import Data

class AliasSampler:
    """Builds an O(1) alias table for weighted sampling."""
    def __init__(self, weights: np.ndarray):
        self.n = len(weights)
        self.prob = np.empty(self.n, dtype=np.float64)
        self.alias = np.empty(self.n, dtype=np.int32)

        # normalize
        total = weights.sum()
        norm = weights * self.n / total

        small = [i for i, p in enumerate(norm) if p < 1.0]
        large = [i for i, p in enumerate(norm) if p >= 1.0]

        while small and large:
            i = small.pop()
            j = large.pop()
            self.prob[i] = norm[i]
            self.alias[i] = j
            norm[j] = norm[j] - (1.0 - norm[i])
            if norm[j] < 1.0:
                small.append(j)
            else:
                large.append(j)

        for leftover in large + small:
            self.prob[leftover] = 1.0
            self.alias[leftover] = leftover

    def draw(self) -> int:
        i = random.randrange(self.n)
        # with prob self.prob[i] return i else alias[i]
        return i if random.random() < self.prob[i] else self.alias[i]

    def rebuild(self, weights: np.ndarray):
        """Rebuild alias tables when weights have changed significantly."""
        self.__init__(weights)

class RandomizedEdgeContraction:
    def __init__(self, G: nx.Graph, T: int, phi_func):
        """
        G: networkx.Graph
        T: maximum number of contractions
        phi_func: callable (u, v, G) -> float
        """
        self.G_orig = G
        self.T = T
        self.phi = phi_func

    def initialize(self):
        # 1) deep‐copy the graph
        self.Gc = copy.deepcopy(self.G_orig)
        self.Gc = to_networkx(self.Gc, node_attrs=['x', 'y'])

        # 2) grab all edges as (u,v) tuples
        #    NetworkX’s public API is .edges(), not ._edges or .edge_index
        self.edges = np.array(list(self.Gc.edges()), dtype=np.int32)

        # 3) compute each φ(u,v,Gc) by unpacking the tuple
        self.weights = np.array([
            self.phi(u, v, self.Gc)
            for u, v in self.edges
        ], dtype=np.float64)

        # 4) total mass & build the alias sampler
        self.total = self.weights.sum()
        self.sampler = AliasSampler(self.weights)


    def coarsen(self) -> nx.Graph:
        self.initialize()
        t = 0

        while t < self.T and self.total > 0:
            t += 1
            if t % 50 == 0:
                print(f"[LV] Iteration {t}: Remaining nodes: {self.Gc.number_of_nodes()}, Remaining edges: {self.Gc.number_of_edges()}, Total weight left: {self.total:.2f}")
            # sample one edge index in O(1)
            idx = self.sampler.draw()
            if self.weights[idx] == 0.0:
                continue

            u, v = self.edges[idx]

            # zero out that edge's weight
            w = self.weights[idx]
            self.total -= w
            self.weights[idx] = 0.0

            # find all edges touching u or v
            mask = (self.edges[:, 0] == u) | (self.edges[:, 1] == u) | \
                   (self.edges[:, 0] == v) | (self.edges[:, 1] == v)

            # subtract their weights too
            removed = self.weights[mask].sum()
            self.total -= removed
            self.weights[mask] = 0.0

            # periodically rebuild alias table to keep it accurate
            if t % 1000 == 0:
                self.sampler.rebuild(self.weights)

            # contract in‐place (no copy)
            nx.contracted_nodes(self.Gc, u, v, self_loops=False, copy=False)

    # 1) Grab one sample x,y so we know the right numpy‐shape and default
        default_x = None
        default_y = 0
        for _, data in self.Gc.nodes(data=True):
            if 'x' in data:
                default_x = data['x']
                default_y = data.get('y', 0)
                break
        if default_x is None:
            raise RuntimeError("No node in Gc has an 'x' attribute to infer shape from")

        # 2) Now every node: fill in missing, then strip out any extras
        for n, data in self.Gc.nodes(data=True):
            # fill in if missing
            data.setdefault('x', np.zeros_like(default_x))
            data.setdefault('y', default_y)

            # remove any attribute that isn’t 'x' or 'y'
            for key in list(data.keys()):
                if key not in ('x', 'y'):
                    del data[key]

        # remove all edge attributes
        for u, v, data in self.Gc.edges(data=True):
            data.clear()

        pyg_graph = from_networkx(self.Gc, group_node_attrs=['x', 'y'])

        return pyg_graph

class TensorizedEdgeContraction:
    def __init__(self, edge_index, num_nodes, x=None, y=None, T=100, device='cpu'):
        self.edge_index = edge_index.clone()
        self.num_nodes = num_nodes
        self.x = x
        self.y = y
        self.T = T
        self.device = device

    def phi(self, deg_u, deg_v):
        # Example: inverse degree sum
        return 1.0 / (deg_u + deg_v + 1e-9)

    def coarsen(self):
        print(f"[Tensorized LV] Starting contraction on {self.num_nodes} nodes, {self.edge_index.size(1)} edges, {self.T} contractions, device={self.device}")
        edge_index = self.edge_index.to(self.device)
        N = self.num_nodes

        start_deg = time.time()
        deg = torch.bincount(edge_index.flatten(), minlength=N)
        print(f"[Tensorized LV] Degree vector computed in {time.time() - start_deg:.2f}s")

        t0 = time.time()
        for t in range(self.T):
            if edge_index.size(1) == 0:
                print(f"[Tensorized LV] No more edges left to contract at iter {t}")
                break

            # Compute phi for all edges (vectorized)
            u = edge_index[0]
            v = edge_index[1]
            weights = self.phi(deg[u], deg[v])
            idx = torch.randint(0, edge_index.size(1), (1,)).item()

            # Contract edge u[idx], v[idx]
            contract_u = u[idx].item()
            contract_v = v[idx].item()

            # Merge nodes in edge_index
            edge_index = edge_index.clone()
            edge_index[edge_index == contract_v] = contract_u
            # Remove self-loops
            mask = edge_index[0] != edge_index[1]
            edge_index = edge_index[:, mask]

            # Optional: Update features, labels, degs here as needed

            if (t + 1) % 1 == 0:
                print(f"[Tensorized LV] Iter {t+1}: Edges left {edge_index.size(1)}")

        # Return PyG Data or edge_index
        print(f"[Tensorized LV] Finished contraction. Remaining edges: {edge_index.size(1)}")
        return edge_index