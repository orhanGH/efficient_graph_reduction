import time
import logging
import torch
import numpy as np
import scipy.sparse as spr
from torch_geometric.utils import coalesce

log = logging.getLogger("REC.cpu")

@torch.no_grad()
def rec_batched_contract(edge_index, num_nodes, rounds=3, frac=0.10, device='cpu'):
    """
    CPU-first randomized heavy-edge contraction that avoids multinomial on huge E.
    Returns:
      edge_index_coarse (2, E_c) on CPU,
      parent_final (N,) mapping each original node -> final contiguous cluster id [0..N_c-1].
    """
    t0 = time.time()
    ei = edge_index.to('cpu', non_blocking=True).contiguous()
    N0 = int(num_nodes)

    # original->current cluster id map (updated each round)
    orig2cur = torch.arange(N0, dtype=torch.long)

    curN = N0
    log.info(f"start: N={N0:,}, E={ei.size(1) if ei.numel() else 0:,}, rounds={rounds}, frac={frac}")

    for r in range(rounds):
        t_round = time.time()
        if ei.numel() == 0 or curN <= 1:
            log.info(f"round {r+1}/{rounds}: early stop (E={ei.size(1) if ei.numel() else 0:,}, curN={curN:,})")
            break

        u, v = ei[0], ei[1]
        E = ei.size(1)

        # ---- degrees
        t_deg = time.time()
        deg = torch.zeros(curN, dtype=torch.float32)
        one = torch.ones(E)
        deg.scatter_add_(0, u, one)
        deg.scatter_add_(0, v, one)
        log.info(f"round {r+1}: deg() done in {time.time() - t_deg:.2f}s")

        # ---- sampling
        t_samp = time.time()
        score = 1.0 / (deg[u] + deg[v] + 1e-9)
        k = max(1, int(frac * E))
        p = min(1.0, 2.5 * k / float(E))  # oversample then prune
        cand_mask = torch.rand(E) < p
        cand = cand_mask.nonzero(as_tuple=True)[0]
        if cand.numel() == 0:
            cand = torch.randint(0, E, (min(k, E),))
        if cand.numel() > k:
            sel = torch.topk(score[cand], k, sorted=False).indices
            idx = cand[sel]
        else:
            idx = cand
        log.info(f"round {r+1}: sample() k={k:,}, cand={cand.numel():,} in {time.time() - t_samp:.2f}s")

        # ---- union-find
        t_union = time.time()
        parent = torch.arange(curN, dtype=torch.long)

        su, sv = u[idx], v[idx]
        for a, b in zip(su.tolist(), sv.tolist()):
            ra = parent[a].item()
            rb = parent[b].item()
            if ra != rb:
                parent[rb] = ra
        log.info(f"round {r+1}: union() merged ~{idx.numel():,} pairs in {time.time() - t_union:.2f}s")

        # ---- path compression over all nodes (bounded)
        t_find = time.time()
        a = torch.arange(curN, dtype=torch.long)
        # bounded pointer-jumping to avoid pathological infinite loops
        max_iter = 20
        iters = 0
        while iters < max_iter:
            pa = parent[a]
            ppa = parent[pa]
            if torch.equal(pa, ppa):
                break
            parent[a] = ppa
            iters += 1
        if iters == max_iter:
            log.warning(f"round {r+1}: path compression hit max_iter={max_iter}, continuing anyway")
        log.info(f"round {r+1}: find()/compress_all() iters={iters} in {time.time() - t_find:.2f}s")

        # ---- relabel
        t_relabel = time.time()
        reps_unique, node2cluster = torch.unique(parent[a], return_inverse=True)
        curN_new = reps_unique.numel()
        log.info(f"round {r+1}: relabel() {curN:,}->{curN_new:,} in {time.time() - t_relabel:.2f}s")

        # ---- coalesce (fast path if torch_sparse available)
        t_coal = time.time()
        ei_tmp = torch.stack([node2cluster[u], node2cluster[v]], dim=0)
        self_mask = (ei_tmp[0] != ei_tmp[1])
        num_self = int((~self_mask).sum().item())
        ei_tmp = ei_tmp[:, self_mask]

        try:
            # faster when torch_sparse is present
            from torch_sparse import coalesce as ts_coalesce
            ei_coal, _ = ts_coalesce(ei_tmp, None, curN_new, curN_new)
            ei = ei_coal
            coal_fast = True
        except Exception:
            from torch_geometric.utils import coalesce as pyg_coalesce
            ei, _ = pyg_coalesce(ei_tmp, None, curN_new, curN_new)
            coal_fast = False

        log.info(
            f"round {r+1}: coalesce({'torch_sparse' if coal_fast else 'pyg'}) "
            f"E->{ei.size(1):,}, self-loops={num_self:,} in {time.time() - t_coal:.2f}s"
        )

        # compose original -> new cluster map
        orig2cur = node2cluster[orig2cur]

        dt = time.time() - t_round
        log.info(
            f"round {r+1}/{rounds} done in {dt:.2f}s | sampled={int(idx.numel()):,} | "
            f"clusters->{curN_new:,} | E->{ei.size(1):,}"
        )
        curN = curN_new

    parent_like = orig2cur.clone()  # contiguous [0..N_c-1]
    log.info(f"done: N_c={curN:,}, E_c={ei.size(1):,}, total={time.time()-t0:.2f}s")
    return ei.cpu(), parent_like.cpu()


def build_C_from_parent(parent, normalize="sqrt"):
    """
    Return coarsening matrix C with shape (N_c × N), where N is original nodes.
    parent: 1D array-like of length N with contiguous cluster id [0..N_c-1].
    """
    t0 = time.time()
    parent_np = np.asarray(parent, dtype=np.int64)
    N = parent_np.size
    # parent_np already contiguous; keep a quick path but still robust:
    reps, inv = np.unique(parent_np, return_inverse=True)  # inv: [0..N_c-1]
    N_c = reps.size

    rows = inv                    # coarse row (cluster)
    cols = np.arange(N)           # original node index
    data = np.ones(N, dtype=np.float32)
    C = spr.csr_matrix((data, (rows, cols)), shape=(N_c, N))

    if normalize == "sqrt":
        sizes = np.asarray(C.sum(axis=1)).ravel()
        with np.errstate(divide='ignore'):
            scale = 1.0 / np.sqrt(sizes)
        scale[~np.isfinite(scale)] = 0.0
        C = spr.diags(scale) @ C

    dt = time.time() - t0
    density = (C.nnz / (C.shape[0] * C.shape[1])) if (C.shape[0] * C.shape[1]) else 0.0
    log.info(f"build_C_from_parent: shape={C.shape}, nnz={C.nnz:,}, density={density:.6e}, elapsed={dt:.2f}s")
    return C
