import torch

def scatter(src, index, dim=-1, dim_size=None, reduce="sum"):
    """
    Fallback for torch_scatter.scatter with signature:
      scatter(src, index, dim, dim_size=None, reduce='sum'/'mean')
    """
    if dim_size is None:
        dim_size = int(index.max()) + 1

    # Prepare output tensor
    out_size = list(src.shape)
    out_size[dim] = dim_size
    out = src.new_zeros(out_size)

    if reduce == "sum":
        # out[index[i], ...] += src[i, ...]
        return out.scatter_add_(dim, index.unsqueeze(-1).expand_as(src), src)

    elif reduce == "mean":
        # first sum...
        summed = out.scatter_add_(dim, index.unsqueeze(-1).expand_as(src), src)
        # then divide by count per index
        counts = src.new_zeros(dim_size)
        ones = src.new_ones(index.size(0))
        counts = counts.scatter_add_(0, index, ones)
        # avoid division by zero
        counts = counts.clamp(min=1).unsqueeze(-1)
        return summed / counts

    else:
        raise ValueError(f"Unsupported reduce mode: {reduce}")


from torch_geometric.utils import softmax

def scatter_softmax(src, index, dim=-1):
    """
    Fallback for torch_scatter.softmax.
    Delegates to PyG’s softmax utility.
    """
    return softmax(src, index, num_nodes=int(index.max())+1)