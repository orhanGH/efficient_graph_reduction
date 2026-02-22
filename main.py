import os
import csv
import copy
import time
import warnings
import gc
import sys
import torch
import numpy as np
import scipy.sparse as spr

try:
    import torch, pyg_lib
    if "\nCUDA:" not in torch._C._dispatch_dump_table('pyg::neighbor_sample'):
        mod = getattr(pyg_lib, 'sampler', getattr(pyg_lib, 'ops'))
        orig = mod.neighbor_sample

        def cpu_neighbor_sample_patch(
            rowptr, col, seed_nodes, num_neighbors,
            node_time=None, edge_time=None, seed_time=None, edge_weight=None,
            csc=False, replace=False, directed=True, disjoint=False,
            temporal_strategy='uniform', return_edge_id=True):
            return torch.ops.pyg.cpu_neighbor_sample(
                rowptr,
                col,
                seed_nodes,
                num_neighbors,
                replace,
                directed,
                temporal_strategy,
                time=node_time,
                seed_time=seed_time
            )

        mod.neighbor_sample = cpu_neighbor_sample_patch 


        print("[WARN] pyg_lib CUDA kernel missing → using CPU neighbor_sample for eval")
except Exception as e:
    print("[WARN] Could not patch pyg_lib fallback:", e)

try:
    import pygsp as gsp
except Exception:
    gsp = None  
def _adapt_features_for_og_eval(global_graph, reduced_graph, device):
    import torch, copy
    F_og  = global_graph.x.size(1)
    F_red = reduced_graph.x.size(1)
    if F_og == F_red:
        return global_graph  

    print(f"[GCond] OG feature adapter via PCA: {F_og} → {F_red}")
    X = global_graph.x.float().to(device, non_blocking=True)
    mu = X.mean(dim=0, keepdim=True)
    Xc = X - mu
    q = min(F_red, Xc.size(1))
    U, S, V = torch.pca_lowrank(Xc, q=q, center=False)
    Xproj = Xc @ V[:, :q]
    gg = copy.deepcopy(global_graph)
    gg.x = Xproj.detach().cpu() if device.type == "cuda" else Xproj
    return gg

def _index_sort_cpu_fallback(inputs, max_value=None):
    if not torch.is_tensor(inputs):
        inputs = torch.as_tensor(inputs, dtype=torch.long)
    if max_value is not None and not torch.is_tensor(max_value):
        _ = torch.as_tensor(max_value, device=inputs.device) 
    perm = torch.argsort(inputs)
    return inputs[perm], perm

try:
    import torch_geometric.utils._index_sort as _is
    import torch_geometric.utils._coalesce as _co
    _is.index_sort = _index_sort_cpu_fallback
    _co.index_sort = _index_sort_cpu_fallback
except Exception:
    pass

try:
    import pyg_lib
    try:
        _ = pyg_lib.ops.index_sort(torch.tensor([2, 0, 1], dtype=torch.long))
    except Exception:
        pyg_lib.ops.index_sort = _index_sort_cpu_fallback
        print("[patch] Replaced pyg_lib.ops.index_sort with CPU fallback")
except Exception:
    pass

try:
    import torch_sparse.typing as tsp_t
    tsp_t.WITH_INDEX_SORT = False
except Exception:
    pass

try:
    import torch_geometric.typing as tg_typ
    tg_typ.WITH_TORCH_SPARSE = False
except Exception:
    pass
import torch.multiprocessing as mp
from torch_geometric.loader import GraphSAINTNodeSampler
from torch_geometric.utils import subgraph as pyg_subgraph
from torch_geometric.utils import coalesce
from torch_geometric.data import Data as _PyGData
from methods.WIS.wis_gpu_batched import sparsify_batched
import logging
from datetime import datetime



LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(LOG_FILE, encoding="utf-8")],
)
driver_log = logging.getLogger("driver")

def _env_grid(name, default, cast):
    s = os.getenv(name, "")
    if not s:
        return tuple(default)
    return tuple(cast(x.strip()) for x in s.split(","))

LR_GRID_ENV = _env_grid("LR_GRID", (0.05,), float)
HU_GRID_ENV = _env_grid("HU_GRID", (32,), int)

def log_cuda_mem(prefix=""):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        alloc = torch.cuda.memory_allocated() / (1024**3)
        reserv = torch.cuda.memory_reserved() / (1024**3)
        logging.getLogger("mem").info(f"{prefix} CUDA mem: alloc={alloc:.2f}GB, reserved={reserv:.2f}GB")

def log_graph_info(g, name="graph"):
    logging.getLogger("graph").info(
        f"{name}: N={g.num_nodes:,}, E={getattr(g,'num_edges',-1):,}, "
        f"x={None if getattr(g,'x',None) is None else tuple(g.x.shape)}, "
        f"y={None if getattr(g,'y',None) is None else tuple(g.y.shape)}"
    )

def _to_tensor(x, dtype=None):
    if torch.is_tensor(x):
        return x.to(dtype) if dtype is not None else x
    t = torch.as_tensor(x)
    return t.to(dtype) if dtype is not None else t

def sanitize_graph(g: _PyGData) -> _PyGData:
    if isinstance(g, str):
        raise TypeError(f"sanitize_graph() got a string: {g[:120]}...")
    if not isinstance(g, _PyGData):
        raise TypeError(f"sanitize_graph() expected Data, got {type(g)}")

    if getattr(g, 'edge_index', None) is None:
        raise ValueError("Graph has no edge_index")
    g.edge_index = _to_tensor(g.edge_index, torch.long)
    if g.edge_index.dim() != 2 or g.edge_index.size(0) != 2:
        raise ValueError(f"edge_index must be [2, E], got {tuple(g.edge_index.shape)}")

    if getattr(g, 'x', None) is not None:
        g.x = _to_tensor(g.x, torch.float)
    if getattr(g, 'y', None) is not None:
        y = torch.as_tensor(g.y)
        if y.dim() == 2 and y.size(-1) > 1:
            g.y = y.to(torch.float)
        elif y.dim() == 2 and y.size(-1) == 1:
            g.y = y.view(-1).to(torch.long)
        else:
            g.y = y.view(-1).to(torch.long)

    for name in ('train_mask', 'val_mask', 'test_mask'):
        if hasattr(g, name):
            m = getattr(g, name)
            if m is not None:
                setattr(g, name, _to_tensor(m, torch.bool))
    return g

def _dbg_graph(tag: str, g: _PyGData):
    try:
        print(f"[DEBUG {tag}] type={type(g)}, "
              f"x={None if getattr(g,'x',None) is None else tuple(g.x.shape)}, "
              f"y={None if getattr(g,'y',None) is None else tuple(g.y.shape)}, "
              f"edge_index={None if getattr(g,'edge_index',None) is None else tuple(g.edge_index.shape)}")
    except Exception as e:
        print(f"[DEBUG {tag}] failed to inspect: {e}")

def sample_subgraph(data, num_nodes=20000, method='random'):
    N = data.num_nodes
    if num_nodes >= N:
        return data, torch.arange(N)

    if method == 'random':
        subset = torch.randperm(N)[:num_nodes]
    elif method == 'bfs':
        import random
        from torch_geometric.utils import k_hop_subgraph
        center = random.randint(0, N - 1)
        subset, _, _, _ = k_hop_subgraph(center, num_hops=3, edge_index=data.edge_index,
                                         relabel_nodes=False, num_nodes=N)
        subset = subset[:num_nodes]
    else:
        raise NotImplementedError

    edge_index, _ = pyg_subgraph(subset, data.edge_index, relabel_nodes=True, num_nodes=N)

    x = data.x[subset]
    y = data.y[subset]
    new_data = data.__class__(x=x, edge_index=edge_index, y=y)
    new_data.num_nodes = subset.numel()

    for name in ['train_mask', 'val_mask', 'test_mask']:
        if hasattr(data, name):
            setattr(new_data, name, getattr(data, name)[subset])

    return new_data, subset

def get_method_subgraph(graph, method_name, max_nodes=200000):
    method_configs = {
        'Original':   graph.num_nodes,   # Full graph
        'Edge Dropping': graph.num_nodes,
        'WIS':        max_nodes,
        'UGS':        max_nodes,
        'REC':         graph.num_nodes,
        'SCAL-LV':    min(graph.num_nodes, 30_000),
        'GCond':      max(graph.num_nodes, max_nodes),
        'MCond':      max_nodes // 4,
    }
    target_nodes = method_configs.get(method_name, max_nodes)
    print(f"[{method_name}] Target nodes: {target_nodes:,} (original: {graph.num_nodes:,})")

    if target_nodes >= graph.num_nodes:
        return graph, torch.arange(graph.num_nodes)
    else:
        return sample_subgraph(graph, num_nodes=target_nodes)

def get_saint_train_loader(graph, train_mask, batch_size=60000, num_steps=30, num_workers=0):
    if train_mask.dtype != torch.bool:
        train_mask = train_mask.bool()
    data = graph.clone()
    data.train_mask = train_mask
    return GraphSAINTNodeSampler(
        data,
        batch_size=batch_size,
        num_steps=num_steps,
        shuffle=True,
        num_workers=0,
        persistent_workers=False,
        sample_coverage=0,
        pin_memory=False,
    )

def _is_multilabel_graph(g):
    y = getattr(g, "y", None)
    return (y is not None) and (y.dim() == 2) and (y.size(-1) > 1)

def _single_label_view_for_condensation(g):
    from torch_geometric.data import Data
    y = g.y
    if y is None:
        raise RuntimeError("Graph has no labels 'y'.")
    if y.dim() == 1:
        return g, int(y.max().item()) + 1
    if y.dim() == 2 and y.size(-1) > 1:
        Y = y.to(torch.float32)
        argmax_cls = torch.argmax(Y, dim=1)  
        num_classes = Y.size(1)
        g1 = Data(
            x=g.x, edge_index=g.edge_index, y=argmax_cls.to(torch.long),
            train_mask=getattr(g, 'train_mask', None),
            val_mask=getattr(g, 'val_mask', None),
            test_mask=getattr(g, 'test_mask', None),
        )
        g1.num_nodes = g.num_nodes
        return g1, num_classes
    raise RuntimeError(f"Unsupported y shape for condensation: {tuple(y.shape)}")

def _degree_cap_with_scipy(edge_index, num_nodes, deg_cap=20, seed=1234):
    import numpy as np, scipy.sparse as spr
    ei = edge_index.cpu().numpy()
    data = np.ones(ei.shape[1], dtype=np.float32)
    A = spr.coo_matrix((data, (ei[0], ei[1])), shape=(num_nodes, num_nodes)).tocsr()
    A = A.maximum(A.T)
    rng = np.random.default_rng(seed)
    indptr, indices, data = A.indptr, A.indices, A.data
    new_indptr = np.zeros_like(indptr)
    idx_chunks, dat_chunks = [], []
    nnz = 0
    for i in range(A.shape[0]):
        s, e = indptr[i], indptr[i+1]
        d = e - s
        if d > deg_cap:
            keep = rng.choice(d, deg_cap, replace=False)
            keep.sort()
            sel_idx, sel_dat = indices[s:e][keep], data[s:e][keep]
        else:
            sel_idx, sel_dat = indices[s:e], data[s:e]
        idx_chunks.append(sel_idx); dat_chunks.append(sel_dat)
        nnz += sel_idx.size; new_indptr[i+1] = nnz
    if nnz == 0:
        return edge_index
    A_cap = spr.csr_matrix((np.concatenate(dat_chunks), np.concatenate(idx_chunks), new_indptr),
                           shape=A.shape)
    A_cap = A_cap.maximum(A_cap.T) 
    r, c = A_cap.nonzero()
    return torch.tensor(np.vstack([r, c]), dtype=torch.long)

def pyg_to_scipy(graph):
    edge_index = graph.edge_index.cpu().numpy()
    num_nodes = graph.num_nodes
    data = np.ones(edge_index.shape[1], dtype=np.float32)
    A = spr.coo_matrix((data, (edge_index[0], edge_index[1])), shape=(num_nodes, num_nodes))
    return A

def coarsened_mask_from_membership(C, mask):
    if mask.ndim > 1:
        mask = mask.squeeze()
    idx = np.where(mask)[0]
    mask_coarse = np.array((C[:, idx].sum(axis=1) > 0)).squeeze()
    return mask_coarse.astype(mask.dtype)

def _print_masks(g, tag):
    def cnt(m):
        return int(m.sum().item()) if (m is not None and torch.is_tensor(m)) else (int(m.sum()) if isinstance(m, np.ndarray) else -1)
    print(f"[MASKS] {tag}: N={getattr(g, 'num_nodes', -1)} "
          f"train={cnt(getattr(g, 'train_mask', None))} "
          f"val={cnt(getattr(g, 'val_mask', None))} "
          f"test={cnt(getattr(g, 'test_mask', None))}")

def run_single_method_task(graph, method_name, dataset_name, hidden_channels, learning_rate,
                           weight_decay, num_epochs, gpu_config, base_max_nodes,
                           early_stopping_patience, seed, run_number):

    return run_method_single_gpu(
        graph=graph,
        method_name=method_name,
        dataset_name=dataset_name,
        hidden_channels=hidden_channels,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        num_epochs=num_epochs,
        gpu_config=gpu_config,
        base_max_nodes=base_max_nodes,
        early_stopping_patience=early_stopping_patience,
        seed=seed,
        run_number=run_number
    )

def _run_safe_experiment(method_name, reduced_graph, **kwargs):
    reduced_graph = sanitize_graph(reduced_graph)
    _dbg_graph(method_name, reduced_graph)
    return run_experiment_gpu(reduced_graph=reduced_graph, **kwargs)

def run_experiment_gpu(global_graph, reduced_graph, dataset_name, graph_type,
                      hidden_channels, learning_rate, weight_decay, num_epochs,
                      gpu_config, reduction_time=None, train_loader=None,
                      val_loader=None, test_loader=None, extra_train_kwargs=None,
                      early_stopping_patience=20, seed=None, **kwargs):
    from utils.experiment import run_experiment
    return run_experiment(
        global_graph=global_graph,
        reduced_graph=reduced_graph,
        dataset_name=dataset_name,
        graph_type=graph_type,
        hidden_channels=hidden_channels,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        num_epochs=num_epochs,
        device=gpu_config.device,
        reduction_time=reduction_time,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        extra_train_kwargs=extra_train_kwargs,
        early_stopping_patience=early_stopping_patience,
        seed=seed,
        **kwargs
    )

def ensure_rec_size(graph, cap=100_000):
    if graph.num_nodes <= cap:
        return graph, torch.arange(graph.num_nodes)
    print(f"[REC] Subsampling graph to {cap:,} nodes (from {graph.num_nodes:,})")
    return sample_subgraph(graph, num_nodes=cap, method='random')

def _run_method_single_device(graph, method_name, dataset_name, hidden_channels, learning_rate,
                              weight_decay, num_epochs, dev_config, base_max_nodes,
                              early_stopping_patience, seed, run_number):
    try:
        device = dev_config.device
        dev_config.print_memory_usage(f"start {method_name}")
        import torch
        import copy, time
        from utils.gpuOptimizer import get_method_subgraph_gpu_aware
        from utils.experiment import run_experiment as run_experiment_gpu
        from utils.makeMask import make_masks, split_dataset
        from methods.others.simple_drop_edges import drop_edges
        from methods.WIS.wis_gpu_batched import sparsify_batched
        from methods.UGS.model import DeeperGCN
        from methods.SCAL.coarsening_utils import coarsen as scal_coarsen
        from methods.GCond.gcond_agent_transduct import GCond
        from methods.GCond.utils import Pyg2Dpr
        from methods.MCond.mcond_module import MCond
        import numpy as np
        import scipy.sparse as spr


        def _sweep_and_train(run_graph, is_full, tl, vl, zl, base_kwargs,
                             lr_grid=(0.05, 0.01), hu_grid=(32, 64, 128)):
            rows = []
            for hu in hu_grid:
                for lr in lr_grid:
                    print("\n" + "="*70)
                    print(f"[SWEEP] dataset={base_kwargs.get('dataset_name')} | method={base_kwargs.get('graph_type')} | hidden={hu} | lr={lr}")
                    print("="*70)

                    res = _run_safe_experiment(
                        base_kwargs.get('graph_type'),
                        run_graph,
                        global_graph=base_kwargs.get('global_graph'),
                        dataset_name=base_kwargs.get('dataset_name'),
                        graph_type=base_kwargs.get('graph_type'),
                        hidden_channels=hu,
                        learning_rate=lr,
                        weight_decay=base_kwargs.get('weight_decay'),
                        num_epochs=base_kwargs.get('num_epochs'),
                        gpu_config=base_kwargs.get('gpu_config'),
                        reduction_time=base_kwargs.get('reduction_time', 0.0),
                        train_loader=None if is_full else tl,
                        val_loader=None if is_full else vl,
                        test_loader=None if is_full else zl,
                        sampled_to_global_idx=base_kwargs.get('sampled_to_global_idx'),
                        extra_train_kwargs=base_kwargs.get('extra_train_kwargs', {'gcn_cluster_mode': not is_full}),
                        early_stopping_patience=base_kwargs.get('early_stopping_patience'),
                        seed=base_kwargs.get('seed'),
                    )

                    if hasattr(res, '__dict__'):
                        res = vars(res)
                    elif not isinstance(res, dict):
                        res = {}

                    res.update({
                        'hidden_channels': hu,
                        'learning_rate': lr,
                        'num_epochs': base_kwargs.get('num_epochs'),
                        'graph_type': base_kwargs.get('graph_type'),
                        'dataset_name': base_kwargs.get('dataset_name'),
                    })
                    rows.append(res)

            print("\n[SWEEP SUMMARY] {} | {}".format(base_kwargs.get('dataset_name'), base_kwargs.get('graph_type')))
            for r in rows:
                print(f"  hidden={r.get('hidden_channels'):>4}  lr={r.get('learning_rate'):<7}  "
                      f"val={r.get('val_metric')}  test={r.get('test_metric')}  notes={r.get('notes')}")
            return rows



        # dataset flags
        ds = (dataset_name or "").lower()
        is_products  = "products"  in ds
        is_proteins  = "proteins"  in ds
        is_mag       = "mag"       in ds

        # subgraph selection
        if method_name in ('Original',):
            working_graph = graph
            sampled_idx = torch.arange(graph.num_nodes)
            reduction_time = 0.0
        else:
            working_graph, sampled_idx = get_method_subgraph_gpu_aware(
                graph, method_name, dev_config, base_max_nodes
            )
            reduction_time = 0.0

        result = None
        method_notes = f"{dev_config.gpu_name} ({dev_config.gpu_memory_gb:.1f}GB)"

        # training mode chooser
        def graph_fits_fullbatch(g, gpu_mem_gb, hidden=64, layers=2, dtype_bytes=4, safety=0.6):
            N = int(g.num_nodes); E = int(g.num_edges); F = int(g.x.size(1))
            C = int(g.y.max().item()) + 1 if getattr(g, 'y', None) is not None else 1
            x_mem = N * F * dtype_bytes
            edge_mem = 2 * E * 8
            acts = layers * N * hidden * dtype_bytes
            params = (F*hidden + (layers-1)*hidden*hidden + hidden*C) * dtype_bytes
            total_gb = (x_mem + edge_mem + acts + params) / (1024**3)
            return (total_gb / safety) < gpu_mem_gb

        def choose_mode(g, force_sampled=False):
            if getattr(g, "num_edges", 0) > 5_000_000:
                print("[choose_mode] Forcing SAINT due to edge count (>5M edges).")
                force_sampled = True

            def _saint_defaults(phase):
                if phase == 'train':
                    return 15000, 13
                elif phase == 'val':
                    return 256, 10
                elif phase == 'test':
                    return 256, 10
                else:
                    return 1024, 10

            if force_sampled:
                train_bs, train_steps = _saint_defaults('train')
                val_bs,   val_steps   = _saint_defaults('val')
                test_bs,  test_steps  = _saint_defaults('test')

                tl = get_saint_train_loader(
                    g, g.train_mask, batch_size=train_bs, num_steps=train_steps,
                    num_workers=0
                )
                vl = get_saint_train_loader(
                    g, g.val_mask,   batch_size=val_bs,   num_steps=val_steps,
                    num_workers=0
                )
                zl = get_saint_train_loader(
                    g, g.test_mask,  batch_size=test_bs,  num_steps=test_steps,
                    num_workers=0
                )
                return tl, vl, zl, False

            # Try full-batch if it fits; else SAINT
            can_full = (dev_config.device.type == 'cuda') and graph_fits_fullbatch(
                g, dev_config.gpu_memory_gb, hidden=hidden_channels, layers=2, dtype_bytes=4, safety=0.6
            )
            if can_full:
                print(f"[{method_name}] FULL-BATCH on GPU.")
                return None, None, None, True

            print(f"[{method_name}] SAINT on {dev_config.device.type}.")
            train_bs, train_steps = _saint_defaults('train')
            val_bs,   val_steps   = _saint_defaults('val')
            test_bs,  test_steps  = _saint_defaults('test')

            tl = get_saint_train_loader(
                g, g.train_mask, batch_size=train_bs, num_steps=train_steps,
                num_workers=0
            )
            vl = get_saint_train_loader(
                g, g.val_mask,   batch_size=val_bs,   num_steps=val_steps,
                num_workers=0
            )
            zl = get_saint_train_loader(
                g, g.test_mask,  batch_size=test_bs,  num_steps=test_steps,
                num_workers=0
            )
            return tl, vl, zl, False


        # METHODS

        if method_name == 'Original':
            print(f"Processing {dataset_name} with Original Graph")
            tl, vl, zl, is_full = choose_mode(working_graph)
            base_kwargs = dict(
                global_graph=graph,
                dataset_name=dataset_name,
                graph_type=method_name,
                weight_decay=weight_decay,
                num_epochs=num_epochs,
                gpu_config=dev_config,
                reduction_time=0.0,
                sampled_to_global_idx=sampled_idx, 
                extra_train_kwargs={'gcn_cluster_mode': not is_full},
                early_stopping_patience=early_stopping_patience,
                seed=seed,
            )


            rows = _sweep_and_train(
                run_graph=working_graph,
                is_full=is_full, tl=tl, vl=vl, zl=zl,
                base_kwargs=base_kwargs,
                lr_grid=LR_GRID_ENV,
                hu_grid=HU_GRID_ENV,
            )
            dev_config.print_memory_usage(f"end {method_name}")
            return rows

        elif method_name == 'Edge Dropping':
            print(f"Processing {dataset_name} with Edge Dropping")
            keep_frac = 0.65 if is_proteins else 0.50  
            drop_rate = 1.0 - keep_frac

            graph_ed = copy.deepcopy(working_graph)
            t0 = time.time()
            new_edge_index, new_edge_attr = drop_edges(graph_ed, sparsification_rate=keep_frac)
            reduction_time = time.time() - t0

            graph_ed.edge_index = _to_tensor(new_edge_index, torch.long)
            if hasattr(graph_ed, 'edge_attr') and new_edge_attr is not None:
                graph_ed.edge_attr = _to_tensor(new_edge_attr)
            graph_ed = sanitize_graph(graph_ed)

            tl, vl, zl, is_full = choose_mode(working_graph)

            base_kwargs = dict(
                global_graph=graph,
                dataset_name=dataset_name,
                graph_type=method_name,
                weight_decay=weight_decay,
                num_epochs=num_epochs,
                gpu_config=dev_config,
                reduction_time=reduction_time,
                sampled_to_global_idx=sampled_idx,  
                extra_train_kwargs={'gcn_cluster_mode': not is_full},
                early_stopping_patience=early_stopping_patience,
                seed=seed,
            )

            rows = _sweep_and_train(
                run_graph=graph_ed,
                is_full=is_full, tl=tl, vl=vl, zl=zl,
                base_kwargs=base_kwargs,
                lr_grid=LR_GRID_ENV,
                hu_grid=HU_GRID_ENV,
            )
            dev_config.print_memory_usage(f"end {method_name}")
            method_notes += f", Edge keep={int(keep_frac*100)}%"
            return rows

        elif method_name == 'WIS':
            print(f"Processing {dataset_name} with Walk Index Sparsification (GPU-batched)")
            keep_frac = 0.60 if is_proteins else 0.50
            chunk_size = 3_000_000  

            graph_wis = copy.deepcopy(working_graph)
            t0 = time.time()
            reduced_edge_index = sparsify_batched(
                graph_wis, chunk_size=chunk_size, keep_frac=keep_frac, device=device
            )
            reduction_time = time.time() - t0
            print(f"[WIS] finished in {reduction_time:.2f}s")

            graph_wis.edge_index = reduced_edge_index
            graph_wis = sanitize_graph(graph_wis)

            tl, vl, zl, is_full = choose_mode(graph_wis, force_sampled=True)  
            base_kwargs = dict(
                global_graph=graph,
                dataset_name=dataset_name,
                graph_type=method_name,
                weight_decay=weight_decay,
                num_epochs=num_epochs,
                gpu_config=dev_config,
                reduction_time=reduction_time,
                sampled_to_global_idx=sampled_idx,  
                extra_train_kwargs={'gcn_cluster_mode': not is_full},
                early_stopping_patience=early_stopping_patience,
                seed=seed,
            )

            rows = _sweep_and_train(
                run_graph=graph_wis,
                is_full=is_full, tl=tl, vl=vl, zl=zl,
                base_kwargs=base_kwargs,
                lr_grid=LR_GRID_ENV,
                hu_grid=HU_GRID_ENV,
            )
            method_notes += f", WIS keep={int(keep_frac*100)}%, chunk={chunk_size:,}"
            dev_config.print_memory_usage(f"end {method_name}")
            return rows

        elif method_name == 'UGS':
            print(f"Processing {dataset_name} with Unified GNN Sparsification")
            import copy, time
            from torch_geometric.utils import degree
            graph_ugs = copy.deepcopy(working_graph)

            if not hasattr(graph_ugs, 'train_mask') or graph_ugs.train_mask is None:
                train_idx, val_idx, test_idx = split_dataset(range(graph_ugs.num_nodes))
                train_mask, val_mask, test_mask = make_masks(graph_ugs.num_nodes, train_idx, val_idx, test_idx)
                graph_ugs.train_mask, graph_ugs.val_mask, graph_ugs.test_mask = train_mask, val_mask, test_mask

            graph_ugs = sanitize_graph(graph_ugs)
            E0 = graph_ugs.edge_index.size(1)
            N  = graph_ugs.num_nodes

            # Path A: proteins or very large graphs → degree-cap to 30, then  55%, force SAINT
            if is_proteins or E0 > 15_000_000:
                print("[UGS] proteins/huge-graph path: degree-cap then degree-based keep.")
                t0 = time.time()
                deg_cap = 30  
                graph_ugs.edge_index = _degree_cap_with_scipy(graph_ugs.edge_index, N, deg_cap=deg_cap, seed=1234)
                graph_ugs = sanitize_graph(graph_ugs)

                ei = graph_ugs.edge_index
                E  = ei.size(1)
                print(f"[UGS] After degree cap {deg_cap}: {E:,} edges")

                deg_u = degree(ei[0], N, dtype=torch.float32)
                deg_v = degree(ei[1], N, dtype=torch.float32)
                scores = 2.0 * deg_u[ei[0]] * deg_v[ei[1]] / (deg_u[ei[0]] + deg_v[ei[1]] + 1e-6)

                keep_frac = 0.55
                k = max(1, int(keep_frac * E))
                idx = torch.topk(scores.cpu(), k).indices
                keep_mask = torch.zeros(E, dtype=torch.bool); keep_mask[idx] = True

                graph_ugs.edge_index = graph_ugs.edge_index[:, keep_mask]
                if getattr(graph_ugs, 'edge_attr', None) is not None and graph_ugs.edge_attr.size(0) == E:
                    graph_ugs.edge_attr = graph_ugs.edge_attr[keep_mask]
                graph_ugs = sanitize_graph(graph_ugs)
                reduction_time = time.time() - t0

                tl, vl, zl, is_full = choose_mode(graph_ugs, force_sampled=True)
                base_kwargs = dict(
                    global_graph=graph,
                    dataset_name=dataset_name,
                    graph_type=method_name,
                    weight_decay=weight_decay,
                    num_epochs=num_epochs,
                    gpu_config=dev_config,
                    reduction_time=reduction_time,
                    sampled_to_global_idx=sampled_idx, 
                    extra_train_kwargs={'gcn_cluster_mode': not is_full},
                    early_stopping_patience=early_stopping_patience,
                    seed=seed,
                )

                rows = _sweep_and_train(
                    run_graph=graph_ugs,
                    is_full=is_full, tl=tl, vl=vl, zl=zl,
                    base_kwargs=base_kwargs,
                    lr_grid=LR_GRID_ENV,
                    hu_grid=HU_GRID_ENV,
                )

                if isinstance(rows, dict):
                    rows = [rows]

                result = rows
                method_notes += f", UGS deg_cap={deg_cap}, keep=55%"

            # Path B: small/medium → degree scoring, keep 50%, choose mode adaptively
            else:
                print("[UGS] small/medium path: degree-based keep=50%.")
                t0 = time.time()
                ei = graph_ugs.edge_index
                E  = ei.size(1)

                deg_u = degree(ei[0], N, dtype=torch.float32)
                deg_v = degree(ei[1], N, dtype=torch.float32)
                scores = 2.0 * deg_u[ei[0]] * deg_v[ei[1]] / (deg_u[ei[0]] + deg_v[ei[1]] + 1e-6)

                keep_frac = 0.50
                k = max(1, int(keep_frac * E))
                idx = torch.topk(scores.cpu(), k).indices
                keep_mask = torch.zeros(E, dtype=torch.bool); keep_mask[idx] = True

                graph_ugs.edge_index = graph_ugs.edge_index[:, keep_mask]
                if getattr(graph_ugs, 'edge_attr', None) is not None and graph_ugs.edge_attr.size(0) == E:
                    graph_ugs.edge_attr = graph_ugs.edge_attr[keep_mask]
                graph_ugs = sanitize_graph(graph_ugs)
                reduction_time = time.time() - t0

                tl, vl, zl, is_full = choose_mode(graph_ugs)
                base_kwargs = dict(
                    global_graph=graph,
                    dataset_name=dataset_name,
                    graph_type=method_name,
                    weight_decay=weight_decay,
                    num_epochs=num_epochs,
                    gpu_config=dev_config,
                    reduction_time=0.0,
                    sampled_to_global_idx=sampled_idx, 
                    extra_train_kwargs={'gcn_cluster_mode': not is_full},
                    early_stopping_patience=early_stopping_patience,
                    seed=seed,
                )

                rows = _sweep_and_train(
                    run_graph=graph_ugs,
                    is_full=is_full, tl=tl, vl=vl, zl=zl,
                    base_kwargs=base_kwargs,
                    lr_grid=LR_GRID_ENV,
                    hu_grid=HU_GRID_ENV,
                )

                if isinstance(rows, dict):
                    rows = [rows]

                result = rows
                method_notes += ", UGS keep=50%"

        elif method_name == 'REC':
            from torch_geometric.data import Data
            from methods.REC.rec_gpu_batched import rec_batched_contract, build_C_from_parent

            ds = (dataset_name or "").lower()
            log = logging.getLogger(f"REC.{dataset_name}")


            working_graph, sampled_idx = ensure_rec_size(working_graph, cap=100_000)
            log.info(f"Starting REC on {dataset_name} | device={dev_config.device} | "
                     f"N={working_graph.num_nodes:,}, E={working_graph.num_edges:,}")
            log_graph_info(working_graph, name=f"{dataset_name}.working_graph")
            log_cuda_mem("[before REC]")


            if "proteins" in ds:
                cap_deg = int(os.getenv("REC_PROT_CAP_DEG", 20))  
                log.info(f"[REC] (proteins) Degree-capping to ≤{cap_deg} neighbors/node...")
                t_cap = time.time()
                working_graph.edge_index = _degree_cap_with_scipy(
                    working_graph.edge_index, working_graph.num_nodes, deg_cap=cap_deg, seed=1234
                )
                working_graph = sanitize_graph(working_graph)
                E_after_cap = working_graph.edge_index.size(1)
                log.info(f"[REC] After degree-cap({cap_deg}): E={E_after_cap:,} in {time.time()-t_cap:.2f}s")


                target_E = int(os.getenv("REC_PROT_TARGET_E", 1_200_000))  
                if E_after_cap > target_E:
                    keep = target_E
                    log.info(f"[REC] Edge-subsampling proteins E {E_after_cap:,} -> ~{keep:,}")
                    t_sub = time.time()
                    idx = torch.randperm(E_after_cap)[:keep]
                    working_graph.edge_index = working_graph.edge_index[:, idx]
                    working_graph = sanitize_graph(working_graph)
                    log.info(f"[REC] After subsample: E={working_graph.edge_index.size(1):,} in {time.time()-t_sub:.2f}s")


                rounds_rec = 1
                frac_rec   = 0.01
            else:
                rounds_rec = 3
                frac_rec   = 0.10



            is_proteins = ("proteins" in ds)
            use_cpu_rec = is_proteins or (dev_config.device.type != 'cuda')
            rec_device = 'cpu' if use_cpu_rec else 'cuda'
            rounds_rec = 2 if is_proteins else 3
            frac_rec   = 0.05 if is_proteins else 0.10


            edge_index_src = working_graph.edge_index.to(rec_device)
            num_nodes = working_graph.num_nodes


            prefer_cuda = (rec_device == 'cuda')

            t0 = time.time()
            edge_index_rep, parent = rec_batched_contract(
                edge_index_src,
                num_nodes=num_nodes,
                rounds=rounds_rec,
                frac=frac_rec,
                device=rec_device,
                prefer_cuda=(rec_device == 'cuda'),
                e_cuda_max=12_000_000,
            )

            # Build C 
            C = build_C_from_parent(parent, normalize="sqrt")
            N = working_graph.num_nodes
            if C.shape[1] == N:
                pass
            elif C.shape[0] == N:
                log.warning(f"C came back as (N × N_c)={C.shape}; transposing to (N_c × N)")
                C = C.T
            else:
                raise ValueError(f"Unexpected C shape {C.shape} for N={N}")

            log.info(f"Membership C: shape={C.shape}, nnz={C.nnz:,}, "
                     f"density={C.nnz/(C.shape[0]*C.shape[1]):.6e}")

            # Coarse features (CPU, SciPy)
            Xc = torch.from_numpy(C @ working_graph.x.cpu().numpy()).float()

            # Coarse labels
            if _is_multilabel_graph(working_graph):
                y_np  = working_graph.y.to(torch.float32).cpu().numpy()
                denom = np.asarray(C.sum(axis=1)).reshape(-1, 1); denom[denom == 0] = 1.0
                Yc    = (C @ y_np) / denom
                thr   = float(os.getenv("COARSE_LABEL_THRESH", "0.5"))
                Yc    = (Yc >= thr).astype(np.float32)
                yc    = torch.from_numpy(Yc).float()
            else:
                y1 = working_graph.y.view(-1).cpu().numpy()
                C_csr = C.tocsr()
                yy = np.full((C_csr.shape[0],), -1, dtype=np.int64)
                for i in range(C_csr.shape[0]):
                    s, e = C_csr.indptr[i], C_csr.indptr[i+1]
                    members = C_csr.indices[s:e]
                    if members.size:
                        vals, cnts = np.unique(y1[members], return_counts=True)
                        yy[i] = int(vals[np.argmax(cnts)])
                yc = torch.from_numpy(yy).long()

            # Remap rep-edges and coalesce (CPU)
            parent_np = parent.cpu().numpy()
            reps, _ = np.unique(parent_np, return_inverse=True)
            n_c = reps.size
            rep_to_new = -np.ones(parent_np.size, dtype=np.int64)
            rep_to_new[reps] = np.arange(n_c, dtype=np.int64)
            u_new = rep_to_new[edge_index_rep[0].cpu().numpy()]
            v_new = rep_to_new[edge_index_rep[1].cpu().numpy()]
            ei_new = torch.tensor(np.vstack([u_new, v_new]), dtype=torch.long)
            mask = (ei_new[0] != ei_new[1])
            num_self = int((~mask).sum().item())
            ei_new = ei_new[:, mask]
            ei_new, _ = coalesce(ei_new, None, n_c, n_c)

            graph_rec = Data(x=Xc, edge_index=ei_new, y=yc)
            graph_rec.num_nodes = n_c

            # Coarsen masks
            for name in ['train_mask', 'val_mask', 'test_mask']:
                if hasattr(working_graph, name) and getattr(working_graph, name) is not None:
                    mask_coarse = coarsened_mask_from_membership(C, getattr(working_graph, name).cpu().numpy())
                    setattr(graph_rec, name, torch.as_tensor(mask_coarse, dtype=torch.bool))

            reduction_time = time.time() - t0
            log.info(f"REC done in {reduction_time:.2f}s | "
                     f"N: {working_graph.num_nodes:,} -> {graph_rec.num_nodes:,} | "
                     f"E: {working_graph.num_edges:,} -> {graph_rec.num_edges:,} | "
                     f"self-loops removed: {num_self:,}")
            log_graph_info(graph_rec, name=f"{dataset_name}.coarse_graph")
            log_cuda_mem("[after REC build]")

            graph_rec = sanitize_graph(graph_rec)
            tl, vl, zl, is_full = choose_mode(graph_rec)
        
            base_kwargs = dict(
                global_graph=graph,
                dataset_name=dataset_name,
                graph_type=method_name,
                weight_decay=weight_decay,
                num_epochs=num_epochs,
                gpu_config=dev_config,
                reduction_time=reduction_time,
                sampled_to_global_idx=sampled_idx, 
                extra_train_kwargs={'gcn_cluster_mode': not is_full},
                early_stopping_patience=early_stopping_patience,
                seed=seed,
            )

            rows = _sweep_and_train(
                run_graph=graph_rec,
                is_full=is_full, tl=tl, vl=vl, zl=zl,
                base_kwargs=base_kwargs,
                lr_grid=LR_GRID_ENV,
                hu_grid=HU_GRID_ENV,
            )
            method_notes = (f"REC: rounds={rounds_rec}, frac={frac_rec:.3f}, "
                            f"train_dev={dev_config.device.type}, coarseN={graph_rec.num_nodes}")
            dev_config.print_memory_usage(f"end {method_name}")
            return rows

        elif method_name == 'SCAL-LV':
            print(f"Processing {dataset_name} with SCAL Graph Coarsening (Local Variation)")
            import copy, time, numpy as np, scipy.sparse as spr
            import pygsp as gsp
            import torch
            from torch_geometric.data import Data

            graph_scal = copy.deepcopy(working_graph)
            sampled_idx_local = None  

            if is_proteins:
                SCAL_MAX_N = 30_000
                DEG_CAP    = 40   
                K          = 1
                reduction_ratio = 0.12
                if graph_scal.num_nodes > SCAL_MAX_N:
                    print(f"[SCAL-LV] (proteins) BFS cap to {SCAL_MAX_N}.")
                    graph_scal, sampled_idx_local = sample_subgraph(graph_scal, num_nodes=SCAL_MAX_N, method='bfs')
            else:
                DEG_CAP = None
                K = 2
                reduction_ratio = 0.20
                if graph_scal.num_edges > 15_000_000:
                    print("[SCAL-LV] Large graph; using K=1 for speed.")
                    K = 1

            graph_scal = sanitize_graph(graph_scal)

            A = pyg_to_scipy(graph_scal).tocsr()
            A.setdiag(0); A.eliminate_zeros()
            A = A.maximum(A.T)  

            # Optional degree-cap (proteins only)
            if DEG_CAP is not None:
                print(f"[SCAL-LV] Degree-capping adjacency to {DEG_CAP}")
                ei_cap = _degree_cap_with_scipy(graph_scal.edge_index, graph_scal.num_nodes, deg_cap=DEG_CAP, seed=seed)
                graph_scal.edge_index = ei_cap
                graph_scal = sanitize_graph(graph_scal)
                A = pyg_to_scipy(graph_scal).tocsr()
                A.setdiag(0); A.eliminate_zeros()
                A = A.maximum(A.T)

            if is_proteins:
                deg = np.asarray(A.sum(axis=1)).ravel()
                keep = deg > 0
                if keep.sum() == 0:
                    raise RuntimeError("[SCAL-LV] All nodes became isolated after preprocessing.")
                if keep.sum() < A.shape[0]:
                    A = A[keep][:, keep]
                    keep_t = torch.from_numpy(keep).to(torch.bool)
                    if getattr(graph_scal, "x", None) is not None:
                        graph_scal.x = graph_scal.x[keep_t]
                    if getattr(graph_scal, "y", None) is not None:
                        graph_scal.y = graph_scal.y[keep_t]
                    for mname in ("train_mask", "val_mask", "test_mask"):
                        if hasattr(graph_scal, mname) and getattr(graph_scal, mname) is not None:
                            setattr(graph_scal, mname, getattr(graph_scal, mname)[keep_t])
                    graph_scal.num_nodes = int(keep.sum())
                A = A.maximum(A.T)
                A.setdiag(0); A.eliminate_zeros()

            t0 = time.time()
            G = gsp.graphs.Graph(A, lap_type='normalized')

            if is_proteins:
                try:
                    G.set_lmax(2.0)                   
                except Exception:
                    try:
                        object.__setattr__(G, '_lmax', 2.0)   
                    except Exception:

                        G.estimate_lmax()
            else:
                try:
                    G.estimate_lmax()
                except Exception:
                    try:
                        G.set_lmax(2.0)
                    except Exception:
                        object.__setattr__(G, '_lmax', 2.0)

            C, Gc, Call, Gall = scal_coarsen(
                G,
                K=K,
                r=reduction_ratio,
                method="variation_neighborhood",
                algorithm="greedy",
                max_levels=10
            )
            reduction_time = time.time() - t0


            # ---- Build coarse features and labels
            X_np = graph_scal.x.detach().cpu().numpy()
            Xc = C @ X_np

            if graph_scal.y.dim() == 2 and graph_scal.y.size(-1) > 1:
                Y_np = graph_scal.y.detach().cpu().numpy().astype(np.float32)
                Yc   = C @ Y_np
                thr  = float(os.getenv("COARSE_LABEL_THRESH", "0.5"))
                Yc   = (np.asarray(Yc) >= thr).astype(np.float32)
                y_coarse = torch.from_numpy(Yc).float()
            else:
                # single-label: majority vote via soft counts
                y_vec = graph_scal.y.view(-1).detach().cpu().numpy()
                num_classes = int(y_vec.max()) + 1 if y_vec.size > 0 else 1
                onehot = np.eye(num_classes, dtype=np.float32)[y_vec]
                counts = C @ onehot  # [Nc, C]
                y_coarse = torch.from_numpy(np.argmax(counts, axis=1).astype(np.int64)).long()

            #  Coarse adjacency → PyG edge_index
            Wc = Gc.W.tocoo()
            edge_index_coarse = torch.tensor(np.vstack([Wc.row, Wc.col]), dtype=torch.long)
            mask_noself = edge_index_coarse[0] != edge_index_coarse[1]
            edge_index_coarse = edge_index_coarse[:, mask_noself]
            edge_index_coarse, _ = coalesce(edge_index_coarse, None, Gc.N, Gc.N)  # assumes coalesce imported at module level

            x_coarse = torch.from_numpy(np.asarray(Xc)).float()
            graph_coarse = Data(x=x_coarse, edge_index=edge_index_coarse, y=y_coarse)
            graph_coarse.num_nodes = x_coarse.size(0)

            # Project masks if original masks exist; else fresh split
            def _project_mask_bool(Cmat, mask_t):
                if mask_t is None:
                    return None
                m = mask_t.detach().cpu().numpy().astype(np.float32)
                pm = (Cmat @ m) > 0.0 
                return torch.from_numpy(pm.astype(np.bool_))

            has_masks = all([
                hasattr(graph_scal, 'train_mask') and graph_scal.train_mask is not None,
                hasattr(graph_scal, 'val_mask')   and graph_scal.val_mask   is not None,
                hasattr(graph_scal, 'test_mask')  and graph_scal.test_mask  is not None
            ])

            if has_masks:
                graph_coarse.train_mask = _project_mask_bool(C, graph_scal.train_mask)
                graph_coarse.val_mask   = _project_mask_bool(C, graph_scal.val_mask)
                graph_coarse.test_mask  = _project_mask_bool(C, graph_scal.test_mask)
                # Fallback if a split ended up empty
                if (graph_coarse.train_mask.sum() == 0) or (graph_coarse.val_mask.sum() == 0) or (graph_coarse.test_mask.sum() == 0):
                    tr, va, te = split_dataset(range(graph_coarse.num_nodes))
                    trm, vam, tem = make_masks(graph_coarse.num_nodes, tr, va, te)
                    graph_coarse.train_mask, graph_coarse.val_mask, graph_coarse.test_mask = trm, vam, tem
            else:
                tr, va, te = split_dataset(range(graph_coarse.num_nodes))
                trm, vam, tem = make_masks(graph_coarse.num_nodes, tr, va, te)
                graph_coarse.train_mask, graph_coarse.val_mask, graph_coarse.test_mask = trm, vam, tem

            graph_coarse = sanitize_graph(graph_coarse)

            tl, vl, zl, is_full = choose_mode(graph_coarse)
            base_kwargs = dict(
                global_graph=graph,
                dataset_name=dataset_name,
                graph_type=method_name,
                weight_decay=weight_decay,
                num_epochs=num_epochs,
                gpu_config=dev_config,
                reduction_time=reduction_time,
                sampled_to_global_idx=sampled_idx,  # keep your mapping if you have one
                extra_train_kwargs={'gcn_cluster_mode': not is_full},
                early_stopping_patience=early_stopping_patience,
                seed=seed,
            )

            rows = _sweep_and_train(
                run_graph=graph_coarse,
                is_full=is_full, tl=tl, vl=vl, zl=zl,
                base_kwargs=base_kwargs,
                lr_grid=LR_GRID_ENV,
                hu_grid=HU_GRID_ENV,
            )
            method_notes += f", SCAL-LV K={K}, r={reduction_ratio}, Nc={graph_coarse.num_nodes}"
            dev_config.print_memory_usage(f"end {method_name}")
            return rows

        elif method_name == 'GCond':
            print(f"Processing {dataset_name} with Graph Condensation (GCond)")
            import copy, time, numpy as np, torch
            from types import SimpleNamespace
            from torch_geometric.data import Data
            from torch_geometric.utils import degree
            from torch_geometric.utils import subgraph as pyg_subgraph
            from methods.GCond.gcond_agent_transduct import GCond
            from methods.GCond.utils import Pyg2Dpr

            # dataset-aware hyperparams 
            if is_products:
                rate, cond_epochs = 0.08, 1000
                lr_feat, lr_adj, alpha = 0.01, 0.02, 0.70
                hidden_train, embedding_rank = 128, 32
                use_train_only = False
                deg_cap = None
                cap_nodes_for_condense = None
                pca_dim = None
            elif is_mag:
                rate, cond_epochs = 0.08, 1000
                lr_feat, lr_adj, alpha = 0.01, 0.02, 0.70
                hidden_train, embedding_rank = 256, 32
                use_train_only = False
                deg_cap = None
                cap_nodes_for_condense = None
                pca_dim = None
            else:
                rate, cond_epochs = 0.03, 400        
                lr_feat, lr_adj, alpha = 0.01, 0.02, 0.70
                hidden_train, embedding_rank = 64, 16
                use_train_only = True                 
                deg_cap = 20                          
                cap_nodes_for_condense = 50_000       
                pca_dim = 64                          

            # source graph 
            graph_src = copy.deepcopy(working_graph)
            graph_src = sanitize_graph(graph_src)
            from utils.makeMask import make_masks, split_dataset
            if not (hasattr(graph_src, 'train_mask') and hasattr(graph_src, 'val_mask') and hasattr(graph_src, 'test_mask')):
                tr, va, te = split_dataset(range(graph_src.num_nodes))
                trm, vam, tem = make_masks(graph_src.num_nodes, tr, va, te)
                graph_src.train_mask, graph_src.val_mask, graph_src.test_mask = trm, vam, tem

            # proteins degree-cap to limit adjacency blow-up
            if deg_cap is not None:
                print(f"[GCond] Degree-capping to ≤{deg_cap} neighbors/node (pre-condense)")
                ei_cap = _degree_cap_with_scipy(graph_src.edge_index, graph_src.num_nodes, deg_cap=deg_cap, seed=seed)
                graph_src.edge_index = ei_cap
                graph_src = sanitize_graph(graph_src)

            # proteins train-only subgraph to shrink graph
            if use_train_only:
                train_idx = graph_src.train_mask.nonzero(as_tuple=False).view(-1)
                ei_sub, _ = pyg_subgraph(train_idx, graph_src.edge_index, relabel_nodes=True, num_nodes=graph_src.num_nodes)
                x_sub = graph_src.x[train_idx]
                y_sub = graph_src.y[train_idx]
                subN = int(train_idx.numel())
                tr, va, te = split_dataset(range(subN))
                trm, vam, tem = make_masks(subN, tr, va, te)
                graph_src = Data(x=x_sub, edge_index=ei_sub, y=y_sub,
                                 train_mask=trm, val_mask=vam, test_mask=tem)
                graph_src.num_nodes = subN
                graph_src = sanitize_graph(graph_src)
                print(f"[GCond] Train-only subgraph: N={graph_src.num_nodes:,}, E={graph_src.num_edges:,}")

            # proteins hard node cap for condensation
            if cap_nodes_for_condense is not None and graph_src.num_nodes > cap_nodes_for_condense:
                print(f"[GCond] Capping nodes for condensation to {cap_nodes_for_condense:,}")
                deg = degree(graph_src.edge_index[0], graph_src.num_nodes, dtype=torch.long)
                topk = torch.topk(deg, k=cap_nodes_for_condense).indices
                ei_sub, _ = pyg_subgraph(topk, graph_src.edge_index, relabel_nodes=True, num_nodes=graph_src.num_nodes)
                x_sub = graph_src.x[topk]
                y_sub = graph_src.y[topk]
                subN = int(topk.numel())
                tr, va, te = split_dataset(range(subN))
                trm, vam, tem = make_masks(subN, tr, va, te)
                graph_src = Data(x=x_sub, edge_index=ei_sub, y=y_sub,
                                 train_mask=trm, val_mask=vam, test_mask=tem)
                graph_src.num_nodes = subN
                graph_src = sanitize_graph(graph_src)
                print(f"[GCond] After N-cap: N={graph_src.num_nodes:,}, E={graph_src.num_edges:,}")

            # proteins feature PCA on GPU to cut feature size
            if pca_dim is not None and graph_src.x is not None and graph_src.x.size(1) > pca_dim:
                print(f"[GCond] PCA-lowrank feature reduce: {graph_src.x.size(1)} → {pca_dim} (GPU)")
                X = graph_src.x.to(dev_config.device, non_blocking=True).float()
                # center
                mu = X.mean(dim=0, keepdim=True)
                Xc = X - mu
                # pca lowrank
                U, S, V = torch.pca_lowrank(Xc, q=pca_dim, center=False)
                Z = torch.matmul(Xc, V[:, :pca_dim])
                graph_src.x = Z.detach()
                graph_src = sanitize_graph(graph_src)

            # convert multilabel single-label view 
            if _is_multilabel_graph(graph_src):
                graph_src, num_classes = _single_label_view_for_condensation(graph_src)
            else:
                y1 = graph_src.y.view(-1)
                num_classes = int(y1.max().item()) + 1 if y1.numel() > 0 else 1
                graph_src.y = y1.to(torch.long)

            dpr = Pyg2Dpr(graph_src)

            gcond_args = SimpleNamespace(
                reduction_rate=rate,
                lr_feat=lr_feat,
                lr_adj=lr_adj,
                alpha=alpha,
                epochs=cond_epochs,
                embedding_rank=embedding_rank,
                dis_metric='cos',
                nlayers=2,
                hidden=hidden_train,
                dataset=getattr(dpr, "name", "Pyg2Dpr"),
            )

            # small GCN factory
            def _gcn_factory():
                from utils.model import GCN
                return GCN(
                    input_channels=graph_src.x.size(1),
                    hidden_channels=hidden_train,
                    out_channels=num_classes
                )

            # Condense 
            t0 = time.time()
            device_str = 'cuda' if dev_config.device.type == 'cuda' else 'cpu'
            print(f"[GCond] Condensing on {device_str} with AMP "
                  f"(rate={rate}, epochs={cond_epochs}, hidden={hidden_train}, rank={embedding_rank})")
            gcond = GCond(data=dpr, args=gcond_args, device=device_str, model_fn=_gcn_factory)


            try:
                torch.set_float32_matmul_precision('high')
            except Exception:
                pass
            from contextlib import nullcontext
            amp_ctx = torch.amp.autocast("cuda", enabled=False) if device_str == "cuda" else nullcontext()

            if graph_src.x is not None and graph_src.x.dtype != torch.float32:
                graph_src.x = graph_src.x.float()
            with amp_ctx:
                ei_syn, ew_syn, x_syn, y_syn = gcond.condense()
            reduction_time = time.time() - t0

            from torch_geometric.data import Data
            edge_index_syn = ei_syn.to(dev_config.device)
            x_syn = x_syn.detach().to(dev_config.device).float()
            y_syn = y_syn.detach().to(dev_config.device).long()

            graph_syn = Data(x=x_syn, edge_index=edge_index_syn, y=y_syn)
            graph_syn.num_nodes = x_syn.size(0)

            tr, va, te = split_dataset(range(graph_syn.num_nodes))
            trm, vam, tem = make_masks(graph_syn.num_nodes, tr, va, te)
            graph_syn.train_mask, graph_syn.val_mask, graph_syn.test_mask = trm, vam, tem
            graph_syn = sanitize_graph(graph_syn)

            tl = vl = zl = None
            is_full = True
            print("[GCond] Using FULL-BATCH on synthetic graph.")
            import copy
            global_graph_single = copy.deepcopy(graph) 
            if _is_multilabel_graph(global_graph_single):
                global_graph_single, num_classes_glob = _single_label_view_for_condensation(global_graph_single)
            else:
                y1 = global_graph_single.y.view(-1)
                num_classes_glob = int(y1.max().item()) + 1 if y1.numel() > 0 else 1
                global_graph_single.y = y1.to(torch.long)

            global_graph_eval = _adapt_features_for_og_eval(global_graph_single, graph_syn, dev_config.device)

            base_kwargs = dict(
                global_graph=global_graph_eval,   
                dataset_name=dataset_name,
                graph_type=method_name,
                weight_decay=weight_decay,
                num_epochs=num_epochs,
                gpu_config=dev_config,
                reduction_time=reduction_time,
                sampled_to_global_idx=sampled_idx,
                extra_train_kwargs={'gcn_cluster_mode': not is_full},
                early_stopping_patience=early_stopping_patience,
                seed=seed,
                eval_on_original=True, eval_original=True, evaluate_on_original=True,  # harmless aliases
            )
            rows = _sweep_and_train(
                run_graph=graph_syn,
                is_full=is_full, tl=tl, vl=vl, zl=zl,
                base_kwargs=base_kwargs,
                lr_grid=LR_GRID_ENV,
                hu_grid=HU_GRID_ENV,
            )
            method_notes += (f", GCond(rate={rate}, epochs={cond_epochs}, hidden={hidden_train}, "
                             f"rank={embedding_rank}, synN={graph_syn.num_nodes}, "
                             f"degcap={deg_cap}, train_only={use_train_only}, "
                             f"Ncap={cap_nodes_for_condense}, pca={pca_dim})")
            dev_config.print_memory_usage(f"end {method_name}")
            return rows




        elif method_name == 'MCond':
            print(f"Processing {dataset_name} with Mapping-aware Condensation (MCond)")
            import copy, time, numpy as np
            import torch
            from types import SimpleNamespace
            from methods.MCond.mcond_module import MCond       
            from methods.GCond.utils import Pyg2Dpr           


            if is_products:
                rate, cond_epochs, alpha, beta, lr_map = 0.08, 800, 0.60, 50, 0.05
                hidden_train, lr_train, wd_train = 128, 0.003, 5e-4
            elif is_mag:
                rate, cond_epochs, alpha, beta, lr_map = 0.08, 900, 0.60, 50, 0.05
                hidden_train, lr_train, wd_train = 256, 0.003, 5e-4
            else: 
                rate, cond_epochs, alpha, beta, lr_map = 0.05, 600, 0.60, 100, 0.05
                hidden_train, lr_train, wd_train = 128, 0.003, 5e-4
            lr_feat, lr_adj = 0.01, 0.02


            graph_mcond_src = copy.deepcopy(working_graph)
            graph_mcond_src = sanitize_graph(graph_mcond_src)
            dpr = Pyg2Dpr(graph_mcond_src) 

            mcond_args = SimpleNamespace(
                reduction_rate=rate,
                lr_feat=lr_feat,
                lr_adj=lr_adj,
                lr_map=lr_map,
                beta=beta,
                alpha=alpha,
                epochs=cond_epochs,
                hidden=hidden_train,
                dataset=getattr(dpr, "name", "Pyg2Dpr"),
                dis_metric='ours',
                nlayers=2,
            )

            # condensation 
            t0 = time.time()
            try:
                device_str = 'cuda' if dev_config.device.type == 'cuda' else 'cpu'
                mcond = MCond(data=dpr, args=mcond_args, device=device_str)  # __init__(data,args,device) :contentReference[oaicite:12]{index=12}
                adj_dense_syn, x_syn, y_syn, mapping, M = mcond.condense()
            except RuntimeError as e:
                print(f"[MCond] GPU OOM or failure: {e}. Retrying on CPU.")
                mcond = MCond(data=dpr, args=mcond_args, device='cpu')
                adj_dense_syn, x_syn, y_syn, mapping, M = mcond.condense()
            reduction_time = time.time() - t0

            # build PyG synthetic graph
            from torch_geometric.data import Data
            A = adj_dense_syn.detach().to(dev_config.device)
            rows, cols = (A > 0).nonzero(as_tuple=True)
            edge_index_syn = torch.stack([rows, cols], dim=0)
            x_syn = x_syn.detach().to(dev_config.device).float()
            if y_syn.dtype != torch.long:
                y_syn = y_syn.long()
            y_syn = y_syn.to(dev_config.device)

            graph_syn = Data(x=x_syn, edge_index=edge_index_syn, y=y_syn)
            graph_syn.num_nodes = x_syn.size(0)

            # masks for synthetic
            tr, va, te = split_dataset(range(graph_syn.num_nodes))
            trm, vam, tem = make_masks(graph_syn.num_nodes, tr, va, te)
            graph_syn.train_mask, graph_syn.val_mask, graph_syn.test_mask = trm, vam, tem
            graph_syn = sanitize_graph(graph_syn)

            # train (full-batch)
            min_train_epochs = 200
            patience_syn = max(early_stopping_patience, 30)
            tl = vl = zl = None
            is_full = True
            print("[MCond] Using FULL-BATCH on synthetic graph.")

            base_kwargs = dict(
                global_graph=graph,
                dataset_name=dataset_name,
                graph_type=method_name,
                weight_decay=weight_decay,
                num_epochs=num_epochs,
                gpu_config=dev_config,
                reduction_time=0.0,
                sampled_to_global_idx=sampled_idx, 
                extra_train_kwargs={'gcn_cluster_mode': not is_full},
                early_stopping_patience=early_stopping_patience,
                seed=seed,
            )

            _ = _sweep_and_train(
                run_graph=graph_syn,
                is_full=is_full, tl=tl, vl=vl, zl=zl,
                base_kwargs=base_kwargs,
                lr_grid=LR_GRID_ENV,
                hu_grid=HU_GRID_ENV,
            )
            method_notes += f", MCond rate={rate}, epochs={cond_epochs}, beta={beta}, synN={graph_syn.num_nodes}"


        else:
            print(f"Unknown method: {method_name}")
            return None

        def _attach_meta(res):
            if isinstance(res, list):
                for r in res:
                    if isinstance(r, dict):
                        r['method_notes'] = method_notes
                        r['gpu_memory_gb'] = dev_config.gpu_memory_gb
                        r['gpu_name'] = dev_config.gpu_name
                return res
            if isinstance(res, dict):
                res['method_notes'] = method_notes
                res['gpu_memory_gb'] = dev_config.gpu_memory_gb
                res['gpu_name'] = dev_config.gpu_name
                return res
            return res

        result = _attach_meta(result)
        dev_config.print_memory_usage(f"end {method_name}")
        return result

    except Exception as e:
        print(f"[ERROR in _run_method_single_device] {e}")
        dev_config.cleanup_memory()
        return None

def _run_single_seed_process(queue, task_func, task_kwargs):
    try:
        seed = task_kwargs.get('seed', 42)
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        result = task_func(**task_kwargs) 

        if isinstance(result, list):
            for r in result:
                if isinstance(r, dict):
                    r.setdefault('seed', task_kwargs.get('seed'))
                    r.setdefault('run_number', task_kwargs.get('run_number'))
            queue.put(result)
        elif isinstance(result, dict):
            result.setdefault('seed', task_kwargs.get('seed'))
            result.setdefault('run_number', task_kwargs.get('run_number'))
            queue.put([result]) 
        else:
            queue.put([]) 
    except Exception as e:
        print(f"[ERROR in process for seed {task_kwargs.get('seed')}] {e}")
        import traceback
        traceback.print_exc()
        queue.put([])

def run_method_single_gpu(graph, method_name, dataset_name, hidden_channels, learning_rate,
                          weight_decay, num_epochs, gpu_config, base_max_nodes,
                          early_stopping_patience, seed, run_number):
    return _run_method_single_device(
        graph, method_name, dataset_name, hidden_channels, learning_rate,
        weight_decay, num_epochs, gpu_config, base_max_nodes,
        early_stopping_patience, seed, run_number
    )

def run_method_single_cpu(graph, method_name, dataset_name, hidden_channels,
                          learning_rate, weight_decay, num_epochs, device,
                          base_max_nodes, early_stopping_patience, seed, run_number):
    from types import SimpleNamespace
    cpu_config = SimpleNamespace(
        device=torch.device('cpu'),
        gpu_name='CPU',
        gpu_memory_gb=0.0,
        print_memory_usage=lambda *a, **k: None,
        cleanup_memory=lambda : None,
    )
    return _run_method_single_device(
        graph, method_name, dataset_name, hidden_channels, learning_rate,
        weight_decay, num_epochs, cpu_config, base_max_nodes,
        early_stopping_patience, seed, run_number
    )

def create_enhanced_csv_header():
    return [
        'Dataset', 'Graph Type', 'Hidden Channels', 'Learning Rate', 'Weight Decay',
        'Epochs', 'Test Accuracy on Reduced Graph', 'Test Accuracy on Original Graph',
        'Training Time (s)', 'Reduction Time (s)', 'Node Reduction Ratio',
        'Edge Reduction Ratio', 'Memory Reduction Ratio', 'Reduced Nodes',
        'Reduced Edges', 'Total Time (s)', 'Seed', 'Run Number', 'Method Notes'
    ]

def run_method_with_multiple_seeds(task_func, base_task_kwargs, method_name, num_seeds=3, base_seed=42):
    """
    Runs a top-level task function for multiple seeds, each in an isolated process.
    """
    results = []
    ctx = mp.get_context('forkserver')
    q = ctx.Queue()

    for run_idx in range(num_seeds):
        seed = base_seed + run_idx * 1000
        print(f"\n{'='*60}\nSpawning process for {method_name} - Run {run_idx + 1}/{num_seeds} (seed: {seed})\n{'='*60}")

        # Create a copy of the args for this specific run
        current_task_kwargs = base_task_kwargs.copy()
        current_task_kwargs['seed'] = seed
        current_task_kwargs['run_number'] = run_idx + 1

        # The arguments are now the queue, the top-level function, and its kwargs
        args = (q, task_func, current_task_kwargs)

        p = ctx.Process(target=_run_single_seed_process, args=args)
        p.start()
        p.join()
        p.close()

        batch = q.get()  # expect a list
        if isinstance(batch, list):
            results.extend([r for r in batch if isinstance(r, dict)])

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    return results

def main():
    import os, csv, warnings, multiprocessing as mp
    import numpy as np
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    if sys.platform.startswith('linux'):
        try:
            mp.set_start_method('forkserver', force=True)  # safer than spawn for shutdown
        except RuntimeError:
            pass
    else:
        mp.set_start_method('spawn', force=True)  # keep spawn on non-Linux
    warnings.filterwarnings("ignore")

    try:
        from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
        from torch_geometric.data.storage import GlobalStorage
        torch.serialization.add_safe_globals([DataEdgeAttr, DataTensorAttr, GlobalStorage])
    except Exception:
        pass

    # GPU config
    from utils.gpuOptimizer import GPUConfig
    gpu_config = GPUConfig()
    if torch.cuda.is_available():
        gpu_config.device = torch.device('cuda:0')
        gpu_config.gpu_name = torch.cuda.get_device_name(0)
        gpu_config.gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    else:
        print("CUDA not available; staying on CPU.")

    print(f"Using device: {gpu_config.device}")

    # Datasets
    USE_OGBN = False
    if USE_OGBN:
        from utils.ogbnDatasetLoader import load_ogbn_products, load_ogbn_mag, load_ogbn_proteins
        datasets = []
        datasets += load_ogbn_products()
        datasets += load_ogbn_mag()
        datasets += load_ogbn_proteins()
    else:
        from utils.smallDatasetLoader import load_dataset
        datasets = load_dataset()

    # Training hyperparams 
    hidden_channels = 16
    learning_rate = 0.005
    weight_decay = 0
    num_epochs =  2
    num_seeds = 1
    base_max_nodes = 200_000
    early_stopping_patience = float('inf')

    # CSV setup 
    os.makedirs('results', exist_ok=True)
    csv_file = 'results/all_results.csv'
    need_header = (not os.path.exists(csv_file)) or (os.path.getsize(csv_file) == 0)

    from utils.makeMask import make_masks, split_dataset

    with open(csv_file, 'a', newline='') as csv_fh:
        csv_writer = csv.writer(csv_fh, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
        if need_header:
            csv_writer.writerow(create_enhanced_csv_header())
            csv_fh.flush(); os.fsync(csv_fh.fileno())

        # Methods to run
        methods_to_test = ['Original', 'Edge Dropping', 'WIS', 'UGS', 'REC', 'SCAL-LV', 'GCond']

        # iterate datasets
        for dataset_idx, (name, ds_or_graphs) in enumerate(datasets):
            # normalize to a list of graphs
            if isinstance(ds_or_graphs, list):
                graphs = ds_or_graphs
            else:
                try:
                    graphs = [ds_or_graphs[i] for i in range(len(ds_or_graphs))]
                except TypeError:
                    graphs = [ds_or_graphs]

            for graph_idx, graph in enumerate(graphs):
                graph = sanitize_graph(graph)

                if not (hasattr(graph, 'train_mask') and hasattr(graph, 'val_mask') and hasattr(graph, 'test_mask')):
                    if "ogbn-proteins" in name.lower():
                        ds = PygNodePropPredDataset(name="ogbn-proteins", root="data")
                        split_idx = ds.get_idx_split()
                        train_idx, val_idx, test_idx = split_idx["train"], split_idx["valid"], split_idx["test"]

                        N = int(graph.num_nodes)
                        train_mask = torch.zeros(N, dtype=torch.bool); train_mask[train_idx] = True
                        val_mask   = torch.zeros(N, dtype=torch.bool); val_mask[val_idx]   = True
                        test_mask  = torch.zeros(N, dtype=torch.bool); test_mask[test_idx] = True

                        # set masks on THIS graph
                        graph.train_mask = train_mask
                        graph.val_mask   = val_mask
                        graph.test_mask  = test_mask
                    else:
                        train_idx, val_idx, test_idx = split_dataset(range(graph.num_nodes))
                        train_mask, val_mask, test_mask = make_masks(graph.num_nodes, train_idx, val_idx, test_idx)
                        graph.train_mask, graph.val_mask, graph.test_mask = train_mask, val_mask, test_mask

                print(f"\n{'='*80}")
                print(f"DATASET: {name} - Graph {graph_idx + 1}")
                print(f"Processing graph with {graph.num_nodes:,} nodes, {graph.num_edges:,} edges")
                print(f"{'='*80}")
                gpu_config.print_memory_usage(f"before graph {graph_idx}")

                for method_name in methods_to_test:
                    print(f"\n{'-'*60}\nMETHOD: {method_name}\n{'-'*60}")

                    base_task_args = {
                        'graph': graph,
                        'method_name': method_name,
                        'dataset_name': name,
                        'hidden_channels': hidden_channels,
                        'learning_rate': learning_rate,
                        'weight_decay': weight_decay,
                        'num_epochs': num_epochs,
                        'gpu_config': gpu_config,
                        'base_max_nodes': base_max_nodes,
                        'early_stopping_patience': early_stopping_patience,
                    }


                    method_results = run_method_with_multiple_seeds(
                        task_func=run_single_method_task,  
                        base_task_kwargs=base_task_args,   
                        method_name=method_name,
                        num_seeds=num_seeds
                    )

                    if method_results:
                        for result in method_results:
                            hu_used = result.get('hidden_channels', hidden_channels)
                            lr_used = result.get('learning_rate', learning_rate)
                            epochs_used = result.get('num_epochs', num_epochs)

                            csv_writer.writerow([
                                name,
                                method_name,
                                hu_used,
                                lr_used,
                                weight_decay,
                                epochs_used,
                                f"{result.get('test_accuracy', 0):.4f}",
                                f"{result.get('original_accuracy', 0):.4f}",
                                f"{result.get('training_time', 0):.2f}",
                                f"{result.get('reduction_time', 0):.2f}",
                                f"{result.get('node_reduction_ratio', 1):.4f}",
                                f"{result.get('edge_reduction_ratio', 1):.4f}",
                                f"{result.get('memory_reduction_ratio', 1):.4f}",
                                f"{result.get('reduced_nodes', graph.num_nodes):,}",
                                f"{result.get('reduced_edges', graph.num_edges):,}",
                                f"{result.get('total_time', 0):.2f}",
                                result.get('seed', 'N/A'),
                                result.get('run_number', 'N/A'),
                                result.get('method_notes', '')
                            ])
                            csv_fh.flush(); os.fsync(csv_fh.fileno())

                        test_accs = [r.get('test_accuracy', 0) for r in method_results]
                        orig_accs = [r.get('original_accuracy', 0) for r in method_results]
                        times = [r.get('training_time', 0) for r in method_results]
                        print(f"\n{method_name} Summary ({len(method_results)} successful runs):")
                        print(f"  Test Acc:  {np.mean(test_accs):.4f} ± {np.std(test_accs):.4f}")
                        print(f"  Orig Acc:  {np.mean(orig_accs):.4f} ± {np.std(orig_accs):.4f}")
                        print(f"  Time:      {np.mean(times):.2f} ± {np.std(times):.2f}s")
                    else:
                        print(f"{method_name}: All runs failed!")

                    gpu_config.cleanup_memory()
                    gpu_config.print_memory_usage(f"after {method_name}")

                    import gc, torch
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        print(f"\nExperiment completed! Results saved to: {os.path.abspath(csv_file)}")


if __name__ == "__main__":
    main()