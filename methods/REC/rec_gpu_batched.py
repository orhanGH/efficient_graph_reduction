import time
import logging
import torch
import numpy as np
import scipy.sparse as spr
from torch_geometric.utils import coalesce

log = logging.getLogger("REC.api")

# Try to use your real CPU implementation (with its own round logs)
try:
    from .rec_cpu import rec_batched_contract as _rec_cpu_impl
    from .rec_cpu import build_C_from_parent as _build_C_from_parent_impl
    _cpu_impl_available = True
    _cpu_import_error = None
except Exception as e:
    _cpu_impl_available = False
    _cpu_import_error = e
    _rec_cpu_impl = None
    _build_C_from_parent_impl = None

# Minimal, logged CPU fallback (only used if the import above fails)
@torch.no_grad()
def _rec_cpu_fallback(edge_index, num_nodes, rounds=3, frac=0.10, device='cpu'):
    flog = logging.getLogger("REC.fallback")
    flog.warning(
        f"Using fallback CPU REC (import failed: {type(_cpu_import_error).__name__}: {_cpu_import_error})"
    )

    ei = edge_index.to('cpu', non_blocking=True).contiguous()
    N0 = int(num_nodes)

    orig2cur = torch.arange(N0, dtype=torch.long)  # original -> current cluster id
    curN = N0

    for r in range(rounds):
        t_round = time.time()
        if ei.numel() == 0 or curN <= 1:
            flog.info(f"round {r+1}/{rounds}: early stop (E={ei.size(1) if ei.numel() else 0}, curN={curN})")
            break

        u, v = ei[0], ei[1]
        E = ei.size(1)

        deg = torch.zeros(curN, dtype=torch.float32)
        deg.scatter_add_(0, u, torch.ones(E))
        deg.scatter_add_(0, v, torch.ones(E))

        score = 1.0 / (deg[u] + deg[v] + 1e-9)

        k = max(1, int(frac * E))
        p = min(1.0, 2.5 * k / float(E))  # oversample then top-k
        cand_mask = torch.rand(E) < p
        cand = cand_mask.nonzero(as_tuple=True)[0]
        if cand.numel() == 0:
            cand = torch.randint(0, E, (min(k, E),))
        if cand.numel() > k:
            sel = torch.topk(score[cand], k, sorted=False).indices
            idx = cand[sel]
        else:
            idx = cand

        parent = torch.arange(curN, dtype=torch.long)

        def find(a):
            while True:
                pa = parent[a]
                ppa = parent[pa]
                if torch.equal(pa, ppa):
                    break
                parent[a] = ppa
                a = parent[a]
            return parent[a]

        su, sv = u[idx], v[idx]
        for a, b in zip(su.tolist(), sv.tolist()):
            ra = parent[a].item()
            rb = parent[b].item()
            if ra != rb:
                parent[rb] = ra

        before_clusters = int(torch.unique(parent).numel())
        cur_reps = find(torch.arange(curN, dtype=torch.long))
        reps_unique, node2cluster = torch.unique(cur_reps, return_inverse=True)
        curN_new = reps_unique.numel()

        ei = torch.stack([node2cluster[u], node2cluster[v]], dim=0)
        self_mask = (ei[0] != ei[1])
        num_self = int((~self_mask).sum().item())
        ei = ei[:, self_mask]
        ei, _ = coalesce(ei, None, curN_new, curN_new)

        orig2cur = node2cluster[orig2cur]
        dt = time.time() - t_round
        flog.info(
            f"round {r+1}/{rounds}: sampled={int(idx.numel()):,} | "
            f"clusters ~{before_clusters:,}->{curN_new:,} | "
            f"E->{ei.size(1):,} | self-loops removed={num_self:,} | {dt:.2f}s"
        )
        curN = curN_new

    parent_like = orig2cur.clone()  # contiguous 0..N_c-1
    return ei.cpu(), parent_like.cpu()

def _build_C_from_parent_fallback(parent, normalize="sqrt"):
    parent_np = np.asarray(parent, dtype=np.int64)
    N = parent_np.size
    reps, inv = np.unique(parent_np, return_inverse=True)  # inv: [0..N_c-1]
    N_c = reps.size

    rows = inv
    cols = np.arange(N)
    data = np.ones(N, dtype=np.float32)
    C = spr.csr_matrix((data, (rows, cols)), shape=(N_c, N))

    if normalize == "sqrt":
        sizes = np.asarray(C.sum(axis=1)).ravel()
        with np.errstate(divide='ignore'):
            scale = 1.0 / np.sqrt(sizes)
        scale[~np.isfinite(scale)] = 0.0
        C = spr.diags(scale) @ C
    return C

def rec_batched_contract(
    edge_index,
    num_nodes,
    rounds=3,
    frac=0.10,
    device='cpu',
    prefer_cuda=False,
    e_cuda_max=12_000_000,
):
    """
    Public entry point used by main.py.
    We keep contraction on CPU (stable). prefer_cuda/e_cuda_max are accepted for API
    compatibility but ignored unless you later add a CUDA impl.

    Returns:
      edge_index_coarse (2, E_c) [CPU],
      parent           (N,)       [CPU] mapping original node -> contiguous cluster id
    """
    N = int(num_nodes)
    E = int(edge_index.size(1)) if edge_index is not None else 0
    log.info(
        f"rec_batched_contract(entry): requested_device={device}, N={N:,}, E={E:,}, "
        f"rounds={rounds}, frac={frac}"
    )

    t0 = time.time()

    # Use your proper CPU impl if available; otherwise fallback.
    if _cpu_impl_available:
        ei_c, parent = _rec_cpu_impl(edge_index, num_nodes, rounds=rounds, frac=frac, device='cpu')
    else:
        ei_c, parent = _rec_cpu_fallback(edge_index, num_nodes, rounds=rounds, frac=frac, device='cpu')

    dt = time.time() - t0

    # Sanity checks
    if not isinstance(ei_c, torch.Tensor) or not isinstance(parent, torch.Tensor):
        raise TypeError("REC impl must return (Tensor edge_index_coarse, Tensor parent)")
    if parent.numel() != N:
        raise ValueError(f"parent length {parent.numel()} != N {N}")
    if ei_c.dim() != 2 or ei_c.size(0) != 2:
        raise ValueError(f"edge_index_coarse must be [2, E_c], got {tuple(ei_c.shape)}")

    log.info(
        f"rec_batched_contract(exit): E_c={ei_c.size(1):,}, parent.shape={tuple(parent.shape)}, "
        f"elapsed={dt:.2f}s"
    )
    return ei_c, parent

def build_C_from_parent(parent, normalize="sqrt"):
    """
    Returns C with shape (N_c × N). Logs shape and density for debugging.
    """
    t0 = time.time()
    if _cpu_impl_available:
        C = _build_C_from_parent_impl(parent, normalize=normalize)
    else:
        C = _build_C_from_parent_fallback(parent, normalize=normalize)
    dt = time.time() - t0

    if not spr.isspmatrix_csr(C):
        C = C.tocsr()

    nnz = C.nnz
    Nc, N = C.shape
    density = nnz / (Nc * N) if Nc * N > 0 else 0.0
    log.info(f"build_C_from_parent: shape={C.shape}, nnz={nnz:,}, density={density:.6e}, elapsed={dt:.2f}s")
    return C