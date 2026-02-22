import torch
import torch.nn.functional as F
import time
import torch_geometric 
import torch_geometric.data

def maybe_tqdm(it, total, desc, enable, leave=False, position=0):
    if not enable:
        return it
    try:
        from tqdm import tqdm
        return tqdm(
            it, total=total, desc=desc, leave=leave,
            position=position, dynamic_ncols=True
        )
    except Exception:
        return it

def seed_positions_safe(batch, out_rows: int, device):
    if hasattr(batch, "node_norm"):
        for name in ("train_mask", "val_mask", "test_mask"):
            if hasattr(batch, name) and getattr(batch, name) is not None:
                pos = torch.where(getattr(batch, name))[0]
                break
        else:
            pos = torch.arange(batch.y.size(0), device=device)
        if pos.numel() == 0:
            return torch.empty(0, dtype=torch.long, device=device)
        return pos.to(device, non_blocking=True)
    if hasattr(batch, "batch_size"):
        k = int(batch.batch_size) if not isinstance(batch.batch_size, int) else batch.batch_size
        k = max(0, min(k, out_rows))
        return torch.arange(k, device=device)
    if hasattr(batch, "input_id") and batch.input_id is not None:
        idx = batch.input_id
        if not torch.is_tensor(idx): idx = torch.as_tensor(idx, dtype=torch.long)
        if idx.numel() > 0 and int(idx.max()) < out_rows:
            return idx.to(device, non_blocking=True)
    k = max(0, min(int(batch.y.shape[0]), out_rows))
    return torch.arange(k, device=device)


def _sanitize_seed_slice(batch, out, device):
    pos = seed_positions_safe(batch, out_rows=out.size(0), device=device)
    if pos.numel() == 0:
        return None, None

    logits_seed = out.index_select(0, pos)              
    y_seed = batch.y.index_select(0, pos)               

    if y_seed.ndim > 1:
        y_seed = y_seed.argmax(dim=-1)

    y_seed = y_seed.view(-1).long().to(device, non_blocking=True)

    if logits_seed.ndim != 2:
        raise RuntimeError(f"logits_seed.ndim should be 2, got {logits_seed.ndim} with shape {tuple(logits_seed.shape)}")

    if logits_seed.size(0) != y_seed.numel():
        raise RuntimeError(
            f"Seed size mismatch: logits_seed={logits_seed.size(0)} vs y_seed={y_seed.numel()}"
        )

    return logits_seed, y_seed

def train(train_loader_or_data, model, optimizer, criterion, device=None, gcn_cluster_mode=False, progress=True, log_every=20):
    model.train()

    # Tensor path (full-batch) — keep simple timing
    if not hasattr(train_loader_or_data, '__iter__') or isinstance(train_loader_or_data, torch.Tensor):
        data = train_loader_or_data.to(device, non_blocking=True)
        t0 = time.time()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = criterion(out[data.train_mask], data.y[data.train_mask].view(-1).long())
        loss.backward()
        optimizer.step()
        dt = time.time() - t0
        print(f"[train] full-batch | loss={loss.item():.4f} | {dt:.2f}s")
        return float(loss.item())

    # Mini-batch path (NeighborLoader / GraphSAINT)
    loader = train_loader_or_data
    total = len(loader) if hasattr(loader, '__len__') else None
    it = maybe_tqdm(loader, total=total, desc="Train", enable=progress, leave=False, position=0)

    total_loss = 0.0
    num_batches = 0
    ema = None
    t_epoch0 = time.time()
    seen = 0

    for bidx, batch in enumerate(it, start=1):
        t0 = time.time()
        if isinstance(batch, (tuple, list)):
            batch = batch[0]
        batch = batch.to(device, non_blocking=True)
        if hasattr(batch, "y"):
            batch.y = batch.y.view(-1).long()

        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index)

        if gcn_cluster_mode:
            mask = getattr(batch, 'train_mask', None)
            if mask is None:
                mask = torch.ones(batch.x.size(0), dtype=torch.bool, device=device)
            target = batch.y[mask].view(-1).long()
            logits = out[mask]
        else:
            pos = seed_positions_safe(batch, out_rows=out.size(0), device=device)
            if pos.numel() == 0:
                continue
            logits = out.index_select(0, pos)
            target = batch.y.index_select(0, pos).view(-1).long()
        loss = criterion(logits, target)

        try:
            loss.backward()
            optimizer.step()
        except RuntimeError as e:
            if 'out of memory' in str(e).lower():
                print(f"OOM in training batch {bidx}, skipping...")
                torch.cuda.empty_cache()
                continue
            else:
                raise

        num_batches += 1
        total_loss += float(loss.item())
        ema = (0.9 * ema + 0.1 * float(loss.item())) if ema is not None else float(loss.item())

        seen += int(target.numel())
        dt = max(time.time() - t0, 1e-9)
        rate = int(target.numel() / dt)

        if hasattr(it, "set_postfix"):
            it.set_postfix(
                loss=f"{loss.item():.4f}",
                ema=f"{ema:.4f}",
                bps=f"{rate:,}/s",
                batches=num_batches
            )

        if (bidx % log_every) == 0:
            elapsed = time.time() - t_epoch0
            eta = None
            if total:
                frac = bidx / float(total)
                if frac > 0:
                    eta = elapsed * (1/frac - 1)
            eta_str = f"{int(eta//60)}m{int(eta%60)}s" if eta is not None else "?"
            print(f"[train] batch {bidx}/{total or '?'} | loss={loss.item():.4f} ema={ema:.4f} | "
                  f"nodes/s~{rate:,} | elapsed={int(elapsed)}s | eta~{eta_str}")

        # Cleanup
        del batch, out, logits, target, loss
        if device and device.type == 'cuda':
            torch.cuda.empty_cache()

    avg_loss = total_loss / max(num_batches, 1)
    if hasattr(it, "close"):
        it.close()
    return avg_loss

def validate(data, model):
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        pred = out.argmax(dim=1)
        val_correct = pred[data.val_mask] == data.y[data.val_mask].view(-1)
        return int(val_correct.sum()) / int(data.val_mask.sum())

def test(data, model):
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        pred = out.argmax(dim=1)
        test_correct = pred[data.test_mask] == data.y[data.test_mask].view(-1)
        return int(test_correct.sum()) / int(data.test_mask.sum())

def validate_loader(loader, model, device, progress=False):
    model.eval()
    correct = 0
    total = 0

    it = loader
    if progress:
        try:
            from tqdm import tqdm
            it = tqdm(loader, total=len(loader), desc="Val (sampled)", dynamic_ncols=True)
        except Exception:
            pass

    with torch.no_grad():
        for bidx, batch in enumerate(it):
            if isinstance(batch, (tuple, list)):
                batch = batch[0]
            batch = batch.to(device, non_blocking=True)

            out = model(batch.x, batch.edge_index)
            logits_seed, y_seed = _sanitize_seed_slice(batch, out, device)
            if logits_seed is None:
                continue

            pred = logits_seed.argmax(dim=-1)
            correct += int((pred == y_seed).sum().item())
            total   += int(y_seed.numel())

            if bidx < 2:
                print(f"[VAL DEBUG] logits {tuple(logits_seed.shape)}, y {tuple(y_seed.shape)}, "
                      f"batch_acc={(pred == y_seed).float().mean().item():.4f}")

            del batch, out, logits_seed, y_seed, pred
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    acc = correct / max(total, 1)
    if not (0.0 <= acc <= 1.0):
        print(f"[WARN] validate_loader produced out-of-range acc={acc:.4f} (correct={correct}, total={total})")
        acc = max(0.0, min(1.0, acc))
    return acc


def test_loader_func(test_loader, model, device, progress=False):
    model.eval()
    correct = 0
    total = 0

    it = test_loader
    if progress:
        try:
            from tqdm import tqdm
            it = tqdm(test_loader, total=len(test_loader), desc="Test (sampled)", dynamic_ncols=True)
        except Exception:
            pass

    with torch.no_grad():
        for bidx, batch in enumerate(it):
            if isinstance(batch, (tuple, list)):
                batch = batch[0]
            batch = batch.to(device, non_blocking=True)

            out = model(batch.x, batch.edge_index)
            logits_seed, y_seed = _sanitize_seed_slice(batch, out, device)
            if logits_seed is None:
                continue

            pred = logits_seed.argmax(dim=-1)
            correct += int((pred == y_seed).sum().item())
            total   += int(y_seed.numel())

            if bidx < 2:
                print(f"[TEST DEBUG] logits {tuple(logits_seed.shape)}, y {tuple(y_seed.shape)}, "
                      f"batch_acc={(pred == y_seed).float().mean().item():.4f}")

            del batch, out, logits_seed, y_seed, pred
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    acc = correct / max(total, 1)
    if not (0.0 <= acc <= 1.0):
        print(f"[WARN] test_loader_func produced out-of-range acc={acc:.4f} (correct={correct}, total={total})")
        acc = max(0.0, min(1.0, acc))
    return acc