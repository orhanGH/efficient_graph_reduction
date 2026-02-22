import warnings
from typing import Iterable, Tuple, Union
import torch
import numpy as np

IndexLike = Union[Iterable[int], np.ndarray, torch.Tensor, range]

def split_dataset(indices: Union[int, IndexLike],
                  train_ratio: float = 0.75,
                  val_ratio: float = 0.10,
                  seed: int = 42) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    if isinstance(indices, int):
        idx = torch.arange(indices, dtype=torch.long)
    else:
        if isinstance(indices, torch.Tensor):
            idx = indices.clone().detach().long()
        elif isinstance(indices, np.ndarray):
            idx = torch.as_tensor(indices, dtype=torch.long)
        else:
            idx = torch.as_tensor(list(indices), dtype=torch.long)

        if idx.ndim != 1:
            raise ValueError(f"indices must be 1D, got shape {tuple(idx.shape)}")
        idx = torch.unique(idx, sorted=True)

    n = idx.numel()
    if n == 0:
        raise ValueError("received empty index set")

    n_val  = max(int(round(n * val_ratio)), 1)
    n_train = max(int(round(n * train_ratio)), 1)
    n_test = max(n - n_train - n_val, 1)
    if n_train + n_val + n_test > n:
        overflow = n_train + n_val + n_test - n
        n_train = max(n_train - overflow, 1)
        n_test  = max(n - n_train - n_val, 1)

    g = torch.Generator().manual_seed(seed)
    perm = idx[torch.randperm(n, generator=g)]

    train_idx = torch.sort(perm[:n_train]).values
    val_idx   = torch.sort(perm[n_train:n_train+n_val]).values
    test_idx  = torch.sort(perm[n_train+n_val:]).values

    return train_idx, val_idx, test_idx

def _to_long_1d(x: IndexLike, name: str) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        t = x.clone().detach().long()
    elif isinstance(x, np.ndarray):
        t = torch.as_tensor(x, dtype=torch.long)
    else:
        t = torch.as_tensor(list(x), dtype=torch.long)
    if t.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {tuple(t.shape)}")
    return t

def make_masks(n: Union[int, None],
               train_idx: IndexLike,
               val_idx: IndexLike,
               test_idx: IndexLike) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if n is None:
        raise ValueError(
            "make_masks: n is None"            
        )
    n = int(n)

    train_idx = _to_long_1d(train_idx, "train_idx")
    val_idx   = _to_long_1d(val_idx,   "val_idx")
    test_idx  = _to_long_1d(test_idx,  "test_idx")

    for name, t in (("train_idx", train_idx), ("val_idx", val_idx), ("test_idx", test_idx)):
        if t.numel() > 0:
            if t.min().item() < 0:
                bad = int(t[t < 0][0].item())
                raise ValueError(f"{name} contains negative index ")
            if t.max().item() >= n:
                bad = int(t[t >= n][0].item())
                raise ValueError(
                    f"{name} contains out-of-range index "                  
                )

    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask   = torch.zeros(n, dtype=torch.bool)
    test_mask  = torch.zeros(n, dtype=torch.bool)

    train_mask[train_idx] = True
    val_mask[val_idx]     = True
    test_mask[test_idx]   = True

    if (train_mask & val_mask).any() or (train_mask & test_mask).any() or (val_mask & test_mask).any():
        warnings.warn(" train/val/test masks overlap.")

    return train_mask, val_mask, test_mask

def save_masks(train_mask, val_mask, test_mask, path: str = "graph_masks.pt"):
    torch.save({
        'train_mask': train_mask,
        'val_mask':   val_mask,
        'test_mask':  test_mask,
    }, path)

def load_masks(path: str = "graph_masks.pt"):
    d = torch.load(path, map_location='cpu')
    return d['train_mask'], d['val_mask'], d['test_mask']

def attach_masks_to_data(data, train_mask, val_mask, test_mask):

    n = int(getattr(data, 'num_nodes', data.x.size(0)))
    if any(m.numel() != n for m in (train_mask, val_mask, test_mask)):
        raise ValueError("mask lengths do not match data.num_nodes.")
    data.train_mask = train_mask
    data.val_mask   = val_mask
    data.test_mask  = test_mask
    return data

def _extract_splits(split_idx):
    def pick(v):
        if isinstance(v, dict):
            if 'paper' in v:
                v = v['paper']
            else:
                v = next(iter(v.values()))
        t = torch.as_tensor(v, dtype=torch.long).view(-1)
        return t
    return pick(split_idx['train']), pick(split_idx['valid']), pick(split_idx['test'])