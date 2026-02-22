import torch

def sparsify_batched(graph, chunk_size, keep_frac=0.7, device='cuda'):
    edge_index = graph.edge_index
    N = graph.num_nodes
    E = edge_index.size(1)

    deg = torch.bincount(edge_index[0], minlength=N).to(device)

    scores_cpu = torch.empty(E, dtype=torch.float32)
    for s in range(0, E, chunk_size):
        e_chunk = edge_index[:, s:s+chunk_size].to(device)
        src, dst = e_chunk[0], e_chunk[1]

        deg_src = torch.clamp(deg[src], min=1)
        deg_dst = torch.clamp(deg[dst], min=1)
        batch_scores = (1.0 / deg_src + 1.0 / deg_dst)  # placeholder

        scores_cpu[s:s+e_chunk.size(1)] = batch_scores.detach().cpu()
        del e_chunk, src, dst, batch_scores, deg_src, deg_dst
        torch.cuda.empty_cache()

    k = int(keep_frac * E)
    vals, idx = torch.topk(scores_cpu, k)
    keep_mask = torch.zeros(E, dtype=torch.bool)
    keep_mask[idx] = True

    reduced_edge_index = edge_index[:, keep_mask]
    return reduced_edge_index