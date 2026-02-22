from ogb.nodeproppred import PygNodePropPredDataset, NodePropPredDataset
from .makeMask import split_dataset, make_masks, save_masks, load_masks, attach_masks_to_data, _extract_splits
from torch_geometric.utils import to_undirected
from torch_geometric.data import Data
from torch_geometric.data import HeteroData 
import torch


def load_ogbn_products():
    dataset = PygNodePropPredDataset(name="ogbn-products")
    split_idx = dataset.get_idx_split()
    data = dataset[0]
    data.name = "ogbn-products"
    train_mask, val_mask, test_mask = make_masks(data.num_nodes, split_idx['train'], split_idx['valid'], split_idx['test'])
    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask
    return [("ogbn-products", [data])]

def load_ogbn_mag(root='dataset'):
    ds = PygNodePropPredDataset(name='ogbn-mag', root=root)
    split_idx = ds.get_idx_split()
    g = ds[0]

    if hasattr(g, 'node_types') and hasattr(g, 'edge_types'):
        if hasattr(g, 'x_dict'):
            x = g.x_dict['paper']
            y = g.y_dict['paper'].view(-1).long()
            edge_index_dict = g.edge_index_dict
            if ('paper', 'cites', 'paper') in edge_index_dict:
                ei = edge_index_dict[('paper', 'cites', 'paper')]
            elif ('paper', 'cited_by', 'paper') in edge_index_dict:
                ei = edge_index_dict[('paper', 'cited_by', 'paper')]
            else:
                raise KeyError(f"No paper–paper relation; edge_types={getattr(g, 'edge_types', None)}")
        else:
            x = g['paper'].x
            y = g['paper'].y.view(-1).long()
            if ('paper','cites','paper') in g.edge_types:
                ei = g['paper','cites','paper'].edge_index
            elif ('paper','cited_by','paper') in g.edge_types:
                ei = g['paper','cited_by','paper'].edge_index
            else:
                raise KeyError(f"No paper–paper relation; edge_types={getattr(g, 'edge_types', None)}")

        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        ei = ei.to(dev)
        if torch.cuda.is_available():
            ei = ei.to('cuda')
            assert ei.is_cuda, "edge_index not on CUDA before to_undirected"
            ei = to_undirected(ei, num_nodes=x.size(0))
            ei = ei.cpu() 
        else:
            ei = to_undirected(ei, num_nodes=x.size(0))
        ei = ei.cpu()
        data = Data(x=x, edge_index=ei, y=y)
        data.num_nodes = int(x.size(0))
        data.name = "ogbn-mag"

        tr, va, te = split_idx['train'], split_idx['valid'], split_idx['test']
        train_mask, val_mask, test_mask = make_masks(data.num_nodes, tr, va, te)
        data.train_mask, data.val_mask, data.test_mask = train_mask, val_mask, test_mask
        return [("ogbn-mag", [data])]

    if hasattr(g, 'paper_x'):
        x = g.paper_x
        y_raw = g.paper_y if hasattr(g, 'paper_y') else getattr(g, 'y', None)
        if y_raw is None:
            pass
        else:
            y = y_raw.view(-1).long()
            if hasattr(g, 'paper__cites__paper_edge_index'):
                ei = g.paper__cites__paper_edge_index
            elif hasattr(g, 'paper__cited_by__paper_edge_index'):
                ei = g.paper__cited_by__paper_edge_index
            elif hasattr(g, 'edge_index'):
                ei = g.edge_index
            else:
                ei = None
            if ei is not None:
                ei = to_undirected(ei, num_nodes=x.size(0))
                data = Data(x=x, edge_index=ei, y=y)
                data.num_nodes = int(x.size(0))
                data.name = "ogbn-mag"
                tr, va, te = split_idx['train'], split_idx['valid'], split_idx['test']
                train_mask, val_mask, test_mask = make_masks(data.num_nodes, tr, va, te)
                data.train_mask, data.val_mask, data.test_mask = train_mask, val_mask, test_mask
                return [("ogbn-mag", [data])]

    nds = NodePropPredDataset(name='ogbn-mag', root=root)
    split_idx = nds.get_idx_split()

    item = nds[0]             

    if isinstance(item, tuple):
        graph = item[0]
        label_dict = item[1]
    else:
        raise TypeError(f"Unexpected NodePropPredDataset item type: {type(item)}")

    node_feat_dict = graph['node_feat_dict']           
    edge_index_dict = graph['edge_index_dict']          

    import torch
    x = torch.as_tensor(node_feat_dict['paper'])       
    y = torch.as_tensor(label_dict['paper']).view(-1).long()

    if ('paper', 'cites', 'paper') in edge_index_dict:
        ei_np = edge_index_dict[('paper', 'cites', 'paper')]
    elif ('paper', 'cited_by', 'paper') in edge_index_dict:
        ei_np = edge_index_dict[('paper', 'cited_by', 'paper')]
    else:
        raise KeyError(f"[fallback] No paper–paper edge in MAG; keys={list(edge_index_dict.keys())}")

    ei = torch.as_tensor(ei_np, dtype=torch.long)
    ei = to_undirected(ei, num_nodes=x.size(0))

    data = Data(x=x, edge_index=ei, y=y)
    data.num_nodes = int(x.size(0))
    data.name = "ogbn-mag"

    tr, va, te = _extract_splits(split_idx)
    train_mask, val_mask, test_mask = make_masks(data.num_nodes, tr, va, te)
    data.train_mask, data.val_mask, data.test_mask = train_mask, val_mask, test_mask

    return [("ogbn-mag", [data])]

def load_ogbn_proteins(root='dataset'):
    ds = PygNodePropPredDataset(name='ogbn-proteins', root=root)
    split_idx = ds.get_idx_split()
    g = ds[0]  

    if hasattr(g, 'edge_index') and g.edge_index is not None:
        g.edge_index = to_undirected(g.edge_index, num_nodes=g.num_nodes)

    if hasattr(g, 'y') and g.y is not None:
        if g.y.dim() == 2 and g.y.size(-1) == 1:
            g.y = g.y.view(-1).long()
        elif g.y.dim() == 1:
            g.y = g.y.long()
        else:
            g.y = g.y.float()

    tr, va, te = split_idx['train'], split_idx['valid'], split_idx['test']
    num_nodes = int(g.num_nodes)

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask   = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask  = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[tr] = True
    val_mask[va]   = True
    test_mask[te]  = True

    g.train_mask = train_mask
    g.val_mask   = val_mask
    g.test_mask  = test_mask
    g.name = "ogbn-proteins"

    if not hasattr(g, 'x') or g.x is None:
        deg = torch.bincount(g.edge_index[0], minlength=num_nodes).view(-1, 1).to(torch.float)
        g.x = deg

    return [("ogbn-proteins", [g])]