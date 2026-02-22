import time
import torch
import numpy as np
from torch_geometric.loader import NeighborLoader

from .model import GCN
from .tvt import (
    train, test, validate,
    validate_loader, test_loader_func,
    _sanitize_seed_slice,
)

def maybe_tqdm(it, total, desc, enable, leave=False):
    if not enable:
        return it
    try:
        from tqdm import tqdm
        return tqdm(it, total=total, desc=desc, leave=leave, dynamic_ncols=True)
    except Exception:
        return it

def _as_one_batch_loader(data):
    return [data]

def _len_safe(obj):
    try:
        return len(obj)
    except Exception:
        return None

def sample_subgraph(data, num_nodes=20000, method='random'):
    try:
        from torch_geometric.utils import subgraph as pyg_subgraph, k_hop_subgraph
        import random
        N = data.num_nodes
        if num_nodes >= N:
            return data, torch.arange(N)

        if method == 'random':
            subset = torch.randperm(N)[:num_nodes]
        elif method == 'bfs':
            center = random.randint(0, N - 1)
            subset, _, _, _ = k_hop_subgraph(center, num_hops=3, edge_index=data.edge_index,
                                             relabel_nodes=False, num_nodes=N)
            subset = subset[:num_nodes]
        else:
            subset = torch.randperm(N)[:num_nodes]

        edge_index, _ = pyg_subgraph(subset, data.edge_index, relabel_nodes=True, num_nodes=N)

        x = data.x[subset]
        y = data.y[subset]
        new_data = data.__class__(x=x, edge_index=edge_index, y=y)
        new_data.num_nodes = subset.numel()
        for name in ['train_mask', 'val_mask', 'test_mask']:
            if hasattr(data, name) and getattr(data, name) is not None:
                setattr(new_data, name, getattr(data, name)[subset])
        return new_data, subset
    except Exception:
        return data, torch.arange(data.num_nodes)

def _is_multilabel_y(y: torch.Tensor) -> bool:
    return y is not None and y.dim() == 2 and y.size(-1) > 1

def _infer_out_dim_and_task(y: torch.Tensor):
    if _is_multilabel_y(y):
        return y.size(-1), True
    return int(y.max().item()) + 1, False

def _bce_pos_weight_from_mask(y: torch.Tensor, mask: torch.Tensor):
    if mask is None or mask.sum() == 0:
        return None
    ys = y[mask]  # [M, C]
    pos = ys.sum(dim=0) + 1e-6
    neg = ys.size(0) - pos + 1e-6
    return (neg / pos).clamp(min=0.1, max=100.0)

def _roc_auc_macro(y_true: np.ndarray, y_score: np.ndarray):
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(y_true, y_score, average="macro"))
    except Exception:
        C = y_true.shape[1]
        aucs = []
        for c in range(C):
            yt = y_true[:, c].astype(np.float32)
            ys = y_score[:, c].astype(np.float32)
            if yt.max() == yt.min():
                continue
            order = np.argsort(-ys)
            yt = yt[order]; ys = ys[order]
            tp = np.cumsum(yt)
            fp = np.cumsum(1 - yt)
            tpr = tp / max(tp[-1], 1.0)
            fpr = fp / max(fp[-1], 1.0)
            aucs.append(float(np.trapz(tpr, fpr)))
        if len(aucs) == 0:
            return float("nan")
        return float(np.mean(aucs))

def _f1_macro_at_threshold(y_true: np.ndarray, y_score: np.ndarray, thr: float = 0.5):
    y_pred = (y_score >= thr).astype(np.int8)
    eps = 1e-6
    C = y_true.shape[1]
    f1s = []
    for c in range(C):
        tp = ((y_pred[:, c] == 1) & (y_true[:, c] == 1)).sum()
        fp = ((y_pred[:, c] == 1) & (y_true[:, c] == 0)).sum()
        fn = ((y_pred[:, c] == 0) & (y_true[:, c] == 1)).sum()
        prec = tp / max(tp + fp, 1)
        rec  = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, eps)
        f1s.append(f1)
    return float(np.mean(f1s))

def get_method_subgraph(graph, method_name, max_nodes=200000):
    method_configs = {
        'Original':   graph.num_nodes,
        'Edge Dropping': graph.num_nodes,
        'WIS':        max_nodes,
        'UGS':        max_nodes,
        'REC':         graph.num_nodes,
        'SCAL-LV':    max_nodes,
        'GCond':      max_nodes // 2,
        'MCond':      max_nodes // 4,
    }

    target_nodes = method_configs.get(method_name, max_nodes)
    print(f"[{method_name}] Target nodes: {target_nodes:,} (original: {graph.num_nodes:,})")

    if target_nodes >= graph.num_nodes:
        return graph, torch.arange(graph.num_nodes)
    else:
        return sample_subgraph(graph, num_nodes=target_nodes)

def compute_comprehensive_metrics(global_graph, reduced_graph, reduction_time, training_time):
    original_nodes = int(global_graph.num_nodes)
    original_edges = int(global_graph.num_edges)
    reduced_nodes  = int(reduced_graph.num_nodes)
    reduced_edges  = int(reduced_graph.num_edges)

    node_reduction_ratio = reduced_nodes / max(original_nodes, 1)
    edge_reduction_ratio = reduced_edges / max(original_edges, 1)

    F = int(global_graph.x.size(1)) if getattr(global_graph, 'x', None) is not None else 1
    original_memory = (original_nodes * F * 4 + original_edges * 2 * 8) / (1024**2)
    F_red = int(reduced_graph.x.size(1)) if getattr(reduced_graph, 'x', None) is not None else F
    reduced_memory  = (reduced_nodes * F_red * 4 + reduced_edges * 2 * 8) / (1024**2)
    memory_reduction_ratio = reduced_memory / max(original_memory, 1e-9)

    total_time = (reduction_time or 0.0) + (training_time or 0.0)

    node_removed_pct = (1 - node_reduction_ratio) * 100
    edge_removed_pct = (1 - edge_reduction_ratio) * 100

    return {
        'original_nodes': original_nodes,
        'reduced_nodes': reduced_nodes,
        'original_edges': original_edges,
        'reduced_edges': reduced_edges,
        'node_reduction_ratio': node_reduction_ratio,
        'edge_reduction_ratio': edge_reduction_ratio,
        'memory_reduction_ratio': memory_reduction_ratio,
        'original_memory_mb': original_memory,
        'reduced_memory_mb': reduced_memory,
        'reduction_time': reduction_time or 0.0,
        'training_time': training_time or 0.0,
        'total_time': total_time
    }

def run_multiple_seeds(experiment_func, num_runs=3, base_seed=42):
    results = []
    seeds = [base_seed + i * 1000 for i in range(num_runs)]
    for run_idx, seed in enumerate(seeds):
        print(f"\n=== Run {run_idx + 1}/{num_runs} with seed {seed} ===")
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        try:
            result = experiment_func(seed=seed)
            results.append(result)
        except Exception as e:
            print(f"Run {run_idx + 1} failed: {e}")
            continue

    if not results:
        return None

    test_accs = [r.get('test_accuracy', 0.0) for r in results]
    og_accs   = [r.get('original_accuracy', 0.0) for r in results]
    times     = [r.get('training_time', 0.0) for r in results]
    return {
        'test_accuracy_mean': float(np.mean(test_accs)),
        'test_accuracy_std':  float(np.std(test_accs)),
        'original_accuracy_mean': float(np.mean(og_accs)),
        'original_accuracy_std':  float(np.std(og_accs)),
        'training_time_mean': float(np.mean(times)),
        'training_time_std':  float(np.std(times)),
        'num_successful_runs': len(results),
        'all_results': results
    }

def _extract_seed_logits_targets(batch, out):
    if hasattr(batch, "train_mask") and batch.train_mask is not None:
        m = batch.train_mask
        return out[m], batch.y[m]
    if hasattr(batch, "batch_size"):
        m = int(batch.batch_size)
        return out[:m], batch.y[:m]
    return out, batch.y

@torch.no_grad()
def eval_on_original_batched(
    model,
    global_graph,
    device,
    batch_size=8192,
    num_neighbors=[-1, -1],
    num_workers=0,
    pin_memory=False,
    progress=True,
    min_batch_size=512,
    is_multilabel=False,):

    import math
    import torch
    from torch_sparse import SparseTensor

    if not hasattr(global_graph, "test_mask") or global_graph.test_mask is None:
        return float("nan")
    test_idx = torch.where(global_graph.test_mask)[0]
    if test_idx.numel() == 0:
        return float("nan")

    def _accumulate_metric(logits_list, y_list):
        if is_multilabel:
            from ogb.nodeproppred import Evaluator
            evaluator = Evaluator(name='ogbn-proteins')
            y_np = torch.cat([y.to(torch.float).cpu() for y in y_list], dim=0).numpy()
            p_np = torch.cat([torch.sigmoid(z).cpu() for z in logits_list], dim=0).numpy()
            return float(evaluator.eval({'y_true': y_np, 'y_pred': p_np})['rocauc'])
        else:
            preds = torch.cat([z.argmax(dim=-1).cpu() for z in logits_list], dim=0)
            ytrue = torch.cat([y.cpu() for y in y_list], dim=0)
            return float((preds == ytrue).sum().item()) / max(int(ytrue.numel()), 1)

    orig_dev = next(model.parameters()).device
    eval_dev = torch.device("cuda") if torch.cuda.is_available() else device
    want_cuda = eval_dev.type == "cuda"

    try:
        has_cuda_kernel = "\nCUDA:" in torch._C._dispatch_dump_table("pyg::neighbor_sample")
    except Exception:
        has_cuda_kernel = False

    if want_cuda and has_cuda_kernel:
        try:
            from pyg_lib.sampler import neighbor_sample as cuda_neighbor_sample  # noqa: F401

            model.to(eval_dev).eval()

            edge_index = global_graph.edge_index
            if edge_index is None:
                return float("nan")
            ei_cpu = edge_index if edge_index.device.type == "cpu" else edge_index.cpu()

            N = int(global_graph.num_nodes)
            adj_t = SparseTensor.from_edge_index(ei_cpu, sparse_sizes=(N, N)).t().to(eval_dev)
            colptr, row, _ = adj_t.csr()

            logits_chunks, y_chunks = [], []
            total_batches = math.ceil(test_idx.numel() / batch_size)

            for b in maybe_tqdm(range(total_batches), total=total_batches,
                                desc=f"OG test (CUDA sampler, bs={batch_size})",
                                enable=progress, leave=False):
                s = b * batch_size
                e = min((b + 1) * batch_size, test_idx.numel())
                seeds = test_idx[s:e].to(eval_dev)

                samp = cuda_neighbor_sample(
                    colptr, row, seeds, num_neighbors,
                    None, None, None, None,
                    True,
                    False,
                    False,
                    False,
                    "uniform",
                    True,
                )

                if isinstance(samp, tuple):
                    row_idx, col_idx, n_id = samp[0], samp[1], samp[2]
                else:
                    row_idx, col_idx, n_id = samp.row, samp.col, samp.node

                local = torch.empty(N, dtype=torch.long, device=eval_dev)
                local[n_id] = torch.arange(n_id.numel(), device=eval_dev)
                src = local[row_idx]
                dst = local[col_idx]
                edge_index_sub = torch.stack([src, dst], dim=0)

                x_sub = global_graph.x[n_id.to("cpu")].to(eval_dev, non_blocking=True)
                y_sub = global_graph.y[n_id.to("cpu")].to(eval_dev, non_blocking=True)

                out = model(x_sub, edge_index_sub)

                keep_mask = torch.isin(n_id, seeds)
                logits_seed = out[keep_mask]
                y_seed = (y_sub[keep_mask].to(torch.float) if is_multilabel else y_sub[keep_mask])

                logits_chunks.append(logits_seed.detach())
                y_chunks.append(y_seed.detach())

                del x_sub, y_sub, edge_index_sub, out, local, keep_mask

            score = _accumulate_metric(logits_chunks, y_chunks)
            if (not is_multilabel) and not (0.0 <= score <= 1.0):
                score = max(0.0, min(1.0, score))
            return score
        finally:
            model.to(orig_dev).eval()

    try:
        edge_index = global_graph.edge_index
        if edge_index is None:
            return float("nan")
        ei_cpu = edge_index if edge_index.device.type == "cpu" else edge_index.cpu()
        N = int(global_graph.num_nodes)
        adj = SparseTensor.from_edge_index(ei_cpu, sparse_sizes=(N, N))
        rowptr, col, _ = adj.csr()

        fanouts = list(int(x) for x in (num_neighbors or []))
        if len(fanouts) == 0:
            fanouts = [-1]

        logits_chunks, y_chunks = [], []
        model.to(eval_dev).eval()

        total_batches = math.ceil(test_idx.numel() / batch_size)
        for b in maybe_tqdm(range(total_batches), total=total_batches,
                            desc=f"OG test (CPU sampler, bs={batch_size})",
                            enable=progress, leave=False):
            s = b * batch_size
            e = min((b + 1) * batch_size, test_idx.numel())
            seeds_cpu = test_idx[s:e].cpu()
            samp = torch.ops.pyg.cpu_neighbor_sample(
                rowptr, col, seeds_cpu, fanouts, False, False, "uniform", None, None
            )

            if isinstance(samp, tuple):
                row_idx, col_idx, n_id = samp[0], samp[1], samp[2]
            else:
                row_idx, col_idx, n_id = samp.row, samp.col, samp.node

            local = torch.empty(N, dtype=torch.long)
            local[n_id] = torch.arange(n_id.numel(), dtype=torch.long)
            src = local[row_idx]
            dst = local[col_idx]
            edge_index_sub = torch.stack([src, dst], dim=0)

            x_sub = global_graph.x[n_id]
            y_sub = global_graph.y[n_id]

            if eval_dev.type == "cuda":
                x_sub = x_sub.to(eval_dev, non_blocking=True)
                y_sub = y_sub.to(eval_dev, non_blocking=True)
                edge_index_sub = edge_index_sub.to(eval_dev, non_blocking=True)

            out = model(x_sub, edge_index_sub)

            keep_mask = torch.isin(n_id.to(eval_dev) if eval_dev.type == "cuda" else n_id,
                                   seeds_cpu.to(eval_dev) if eval_dev.type == "cuda" else seeds_cpu)
            logits_seed = out[keep_mask]
            y_seed = y_sub[keep_mask]
            if is_multilabel:
                y_seed = y_seed.to(torch.float)

            logits_chunks.append(logits_seed.detach().cpu())
            y_chunks.append(y_seed.detach().cpu())

            del x_sub, y_sub, edge_index_sub, out, local, keep_mask
            if eval_dev.type == "cuda":
                torch.cuda.empty_cache()

        score = _accumulate_metric(logits_chunks, y_chunks)
        if (not is_multilabel) and not (0.0 <= score <= 1.0):
            score = max(0.0, min(1.0, score))
        return score
    except Exception:
        pass
    from torch_geometric.loader import NeighborLoader
    loader = NeighborLoader(
        global_graph,
        num_neighbors=num_neighbors,
        input_nodes=test_idx,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=False,
        pin_memory=pin_memory or (device.type == "cuda"),
    )

    model.to(device).eval()
    logits_chunks, y_chunks = [], []
    for batch in maybe_tqdm(loader, total=len(loader),
                            desc=f"OG test (NeighborLoader, bs={batch_size}) on {device.type}",
                            enable=progress, leave=False):
        batch = batch.to(device, non_blocking=(device.type == "cuda"))
        out = model(batch.x, batch.edge_index)
        logits_seed, y_seed = _extract_seed_logits_targets(batch, out)
        logits_chunks.append(logits_seed.detach().cpu())
        y_chunks.append(y_seed.detach().cpu())
        del out, batch
        if device.type == "cuda":
            torch.cuda.empty_cache()

    score = _accumulate_metric(logits_chunks, y_chunks)
    if (not is_multilabel) and not (0.0 <= score <= 1.0):
        score = max(0.0, min(1.0, score))
    return score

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
    return run_method_single_gpu(
        graph, method_name, dataset_name, hidden_channels, learning_rate,
        weight_decay, num_epochs, cpu_config, base_max_nodes,
        early_stopping_patience, seed, run_number
    )

def _train_epoch_multilabel_loader(loader, model, optimizer, criterion, device):
    model.train()
    running = 0.0
    nsteps = 0
    for batch in loader:
        batch = batch.to(device, non_blocking=(device.type == 'cuda'))
        optimizer.zero_grad(set_to_none=True)
        out = model(batch.x, batch.edge_index)  # [B, C]
        logits_seed, y_seed = _extract_seed_logits_targets(batch, out)
        loss = criterion(logits_seed, y_seed.to(torch.float))   # [M, C]
        loss.backward()
        optimizer.step()
        running += float(loss.detach().cpu()); nsteps += 1
        del out, batch, logits_seed, y_seed, loss
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    return running / max(nsteps, 1)

def _train_epoch_multilabel_fullbatch(graph, model, optimizer, criterion, device):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    out = model(graph.x, graph.edge_index)                      # [N, C]
    mask = graph.train_mask
    logits = out[mask]                                          # [M, C]
    ytrue  = graph.y[mask].to(torch.float)                      # [M, C]
    loss = criterion(logits, ytrue)
    loss.backward()
    optimizer.step()
    val = float(loss.detach().cpu())
    del out, logits, ytrue
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return val

def run_experiment_gpu(global_graph, reduced_graph, dataset_name, graph_type,
                      hidden_channels, learning_rate, weight_decay, num_epochs,
                      gpu_config, reduction_time=None, train_loader=None,
                      val_loader=None, test_loader=None, extra_train_kwargs=None,
                      early_stopping_patience=20, seed=None, **kwargs):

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

def run_experiment(
    global_graph, reduced_graph, dataset_name: str,
    graph_type: str, hidden_channels: int,
    learning_rate: float, weight_decay: float,
    num_epochs: int, writer=None, mapping=None,
    reduction_time=None, return_val_acc=False,
    device=None, train_loader=None, val_loader=None, test_loader=None,
    coarse_to_sampled_idx=None, sampled_to_global_idx=None,
    extra_train_kwargs=None, early_stopping_patience=20, seed=None):

    from torch_geometric.data import Data as _PyGData

    if isinstance(reduced_graph, str):
        raise TypeError(f"reduced_graph is a string (first 120 chars): {repr(reduced_graph)[:120]}")
    if not isinstance(reduced_graph, _PyGData):
        raise TypeError(f"reduced_graph must be PyG Data, got {type(reduced_graph)}")

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

    extra_train_kwargs = extra_train_kwargs or {}

    y_all = getattr(global_graph, 'y', None)
    if y_all is None:
        raise ValueError("global_graph must have 'y'")
    out_dim, is_multilabel = _infer_out_dim_and_task(y_all)

    model = GCN(
        input_channels=reduced_graph.x.size(1),
        hidden_channels=hidden_channels,
        out_channels=out_dim,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    if is_multilabel:
        mask_rg = getattr(reduced_graph, 'train_mask', None)
        if mask_rg is not None and int(mask_rg.numel()) == int(getattr(reduced_graph, 'num_nodes', 0)):
            y_pw = reduced_graph.y
            mask_pw = mask_rg
        else:
            mask_pw = getattr(global_graph, 'train_mask', None)
            y_pw = y_all
        pos_w = _bce_pos_weight_from_mask(y_pw.to(torch.float), mask_pw) if mask_pw is not None else None
        if pos_w is not None:
            pos_w = pos_w.to(device)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    else:
        criterion = torch.nn.CrossEntropyLoss()

    use_loader = (train_loader is not None) and (val_loader is not None) and (test_loader is not None)

    if use_loader:
        def safe_tuple_to_data(loader):
            for batch in loader:
                yield batch[0] if isinstance(batch, tuple) else batch
        for name, ld in [('train', train_loader), ('val', val_loader), ('test', test_loader)]:
            it = iter(ld)
            try:
                sample_batch = next(it)
            except StopIteration:
                raise RuntimeError(f"{name}_loader is empty (mask likely empty).")
            if isinstance(sample_batch, tuple):
                if not (hasattr(sample_batch[0], 'x') and hasattr(sample_batch[0], 'edge_index')):
                    raise TypeError(f"{name}_loader yielded tuple with invalid first element")
                if name == 'train':
                    train_loader = safe_tuple_to_data(train_loader)
                elif name == 'val':
                    val_loader = safe_tuple_to_data(val_loader)
                else:
                    test_loader = safe_tuple_to_data(test_loader)
            elif not (hasattr(sample_batch, 'x') and hasattr(sample_batch, 'edge_index')):
                raise TypeError(f"{name}_loader yielded invalid data type: {type(sample_batch)}")

        n_batches = _len_safe(train_loader)
        log_every = 10 if n_batches is None else max(1, n_batches // 10)
        print(f"[TRAINING MODE] Using data loaders (sampled training)")
    else:
        reduced_graph = reduced_graph.to(device)
        log_every = 10
        print(f"[TRAINING MODE] Using full-batch training on device: {device}")

    print(f"Running experiment on {dataset_name} with graph type {graph_type}")
    print(f"Model: {sum(p.numel() for p in model.parameters()):,} parameters")

    eval_reduced_time  = 0.0
    eval_original_time = 0.0

    metrics = compute_comprehensive_metrics(global_graph, reduced_graph, reduction_time, 0.0)
    print(f"Graph reduction: {metrics['reduced_nodes']:,} nodes ({metrics['node_reduction_ratio']:.2%}), "
          f"{metrics['reduced_edges']:,} edges ({metrics['edge_reduction_ratio']:.2%})")
    print(f"Memory reduction: {metrics['reduced_memory_mb']:.1f}MB ({metrics['memory_reduction_ratio']:.2%})")

    # TRAIN
    start_time = time.time()
    val_score = None
    test_score = None
    og_score = None
    best_val_score = -1e9
    patience_counter = 0

    def _metric_with_loader(loader, model, device, mask_kind="val"):
        if is_multilabel:
            from ogb.nodeproppred import Evaluator
            evaluator = Evaluator(name='ogbn-proteins')
            model.eval()
            ys, ps = [], []
            with torch.no_grad():
                for batch in loader:
                    batch = batch.to(device)
                    out = model(batch.x, batch.edge_index)
                    logits_seed, y_seed = _extract_seed_logits_targets(batch, out)
                    ys.append(y_seed.to(torch.float).cpu())
                    ps.append(torch.sigmoid(logits_seed).cpu())
            if len(ys) == 0:
                return float("nan")
            y_np = torch.cat(ys, dim=0).numpy()
            p_np = torch.cat(ps, dim=0).numpy()
            return float(evaluator.eval({'y_true': y_np, 'y_pred': p_np})['rocauc'])
        else:
            if mask_kind == "val":
                return validate_loader(loader, model, device, progress=False)
            else:
                return test_loader_func(loader, model, device, progress=True)


    def _metric_on_graph(graph, model, mask_name="val_mask"):
        model.eval()
        with torch.no_grad():
            out = model(graph.x, graph.edge_index)
            if is_multilabel:
                from ogb.nodeproppred import Evaluator
                evaluator = Evaluator(name='ogbn-proteins')
                mask = getattr(graph, mask_name)
                logits = out[mask]
                ytrue = graph.y[mask].to(torch.float)
                p_np = torch.sigmoid(logits).cpu().numpy()
                y_np = ytrue.cpu().numpy()
                return float(evaluator.eval({'y_true': y_np, 'y_pred': p_np})['rocauc'])
            else:
                pred = out.argmax(dim=-1)
                ytrue = graph.y
                mask = getattr(graph, mask_name)
                correct = int((pred[mask] == ytrue[mask]).sum().item())
                total   = int(mask.sum().item())
                return correct / max(total, 1)


    print("Starting training loop!")
    for epoch in range(1, num_epochs + 1):
        try:
            if use_loader:
                if is_multilabel:
                    avg_loss = _train_epoch_multilabel_loader(
                        train_loader, model, optimizer, criterion, device
                    )
                else:
                    avg_loss = train(
                        train_loader, model, optimizer, criterion,
                        device=device, progress=True, log_every=log_every, **extra_train_kwargs
                    )
            else:
                if is_multilabel:
                    avg_loss = _train_epoch_multilabel_fullbatch(
                        reduced_graph, model, optimizer, criterion, device
                    )
                else:
                    avg_loss = train(
                        _as_one_batch_loader(reduced_graph), model, optimizer, criterion,
                        device=device, progress=True, log_every=log_every, **extra_train_kwargs
                    )

            # VALIDATION
            if (epoch % 5 == 0) or epoch in (1, num_epochs):
                if use_loader and val_loader is not None:
                    try:
                        val_score = _metric_with_loader(val_loader, model, device, mask_kind="val")
                    except RuntimeError as e:
                        if 'out of memory' in str(e).lower():
                            print("[WARN] Val OOM, skipping validation")
                            val_score = float('nan')
                            if device.type == 'cuda': torch.cuda.empty_cache()
                        else:
                            raise
                else:
                    try:
                        val_score = _metric_on_graph(reduced_graph, model, mask_name="val_mask")
                    except RuntimeError as e:
                        if 'out of memory' in str(e).lower():
                            print("[WARN] Val OOM, skipping validation")
                            val_score = float('nan')
                            if device.type == 'cuda': torch.cuda.empty_cache()
                        else:
                            raise

                improved = (val_score > best_val_score) if not np.isnan(val_score) else False
                if improved:
                    best_val_score = val_score
                    patience_counter = 0
                    best_model_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                else:
                    patience_counter += 1

                metric_name = "ROC-AUC" if is_multilabel else "Acc"
                print(f"[Epoch {epoch:3d}/{num_epochs}] Loss: {avg_loss:.4f} | Val {metric_name}: "
                      f"{val_score if val_score is not None else float('nan'):.4f} | Patience: "
                      f"{patience_counter}/{early_stopping_patience}")
                if patience_counter >= early_stopping_patience and epoch >= 50:
                    print(f"Early stopping at epoch {epoch}")
                    if 'best_model_state' in locals():
                        model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})
                    break

            if device.type == 'cuda':
                torch.cuda.empty_cache()

        except Exception as e:
            print(f"Exception in epoch {epoch}: {type(e).__name__} - {e}")
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            break

    training_time = time.time() - start_time

    # Test on reduced
    t0 = time.time()
    if use_loader and test_loader is not None:
        try:
            if is_multilabel:
                test_score = _metric_with_loader(test_loader, model, device, mask_kind="test")
            else:
                test_score = test_loader_func(test_loader, model, device, progress=True)
        except RuntimeError as e:
            if 'out of memory' in str(e).lower():
                print("[WARN] Sampled test OOM — skipping.")
                test_score = None
                if device.type == 'cuda': torch.cuda.empty_cache()
            else:
                raise
    else:
        try:
            if is_multilabel:
                test_score = _metric_on_graph(reduced_graph, model, mask_name="test_mask")
            else:
                test_score = _metric_on_graph(reduced_graph, model, mask_name="test_mask")
        except RuntimeError as e:
            if 'out of memory' in str(e).lower():
                print("[WARN] Full-batch test OOM — skipping.")
                test_score = None
                if device.type == 'cuda': torch.cuda.empty_cache()
            else:
                raise
    eval_reduced_time = time.time() - t0

    #  Eval on original (batched)
    t0 = time.time()
    try:
        eval_dev = torch.device('cuda') if torch.cuda.is_available() else device
        og_score = eval_on_original_batched(
            model, global_graph, eval_dev,
            batch_size=2048, num_neighbors=[15, 10],
            num_workers=0, pin_memory=(eval_dev.type == 'cuda'),
            progress=True, is_multilabel=is_multilabel
        )
        name = "ROC-AUC" if is_multilabel else "accuracy"
        print(f"Final original graph {name} (batched): {og_score:.4f}")
    except Exception as e:
        print(f"[WARN] Final OG eval failed: {e}")
        og_score = None
    eval_original_time = time.time() - t0

    metrics['training_time']       = training_time
    metrics['eval_reduced_time']   = eval_reduced_time
    metrics['eval_original_time']  = eval_original_time
    metrics['total_time']          = (metrics.get('reduction_time', 0.0)
                                      + training_time + eval_reduced_time + eval_original_time)

    metric_label = "ROC-AUC" if is_multilabel else "accuracy"
    print(f"Test {metric_label} (reduced graph): " +
          (f"{test_score:.4f}" if test_score is not None else "N/A"))
    print(f"Original graph {metric_label} (batched): " +
          (f"{og_score:.4f}" if og_score is not None else "N/A"))
    print(f"Training time: {training_time:.2f}s")
    print(f"Graph reduction: {metrics['node_reduction_ratio']:.2%} nodes, {metrics['edge_reduction_ratio']:.2%} edges")

    result = {
        'test_accuracy': float(test_score) if test_score is not None else 0.0,   # ROC-AUC for multilabel
        'original_accuracy': float(og_score) if og_score is not None else 0.0,   # ROC-AUC for multilabel
        'training_time': float(training_time),
        'best_val_accuracy': float(best_val_score if best_val_score is not None else 0.0),
        'epochs_trained': int(epoch),
        **metrics
    }


    if is_multilabel:
        result['method_notes'] = (result.get('method_notes', '') + "; metric=ROC-AUC (macro, multilabel)").strip('; ')

    if return_val_acc:
        return result, val_score
    return result
