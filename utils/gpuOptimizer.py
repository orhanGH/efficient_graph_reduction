import torch
import psutil
import gc

class GPUConfig:

    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.gpu_memory_gb = 0
        self.gpu_name = "CPU"  
        self.recommended_batch_sizes = {}

        if self.device.type == 'cuda':
            self._detect_gpu_specs()
            self._set_recommended_batch_sizes()
            self._setup_gpu_optimizations()
        else:
            self._set_cpu_defaults()

    def _detect_gpu_specs(self):
        if torch.cuda.is_available():
            self.gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            self.gpu_name = torch.cuda.get_device_name(0)
            print(f"GPU detected: {self.gpu_name}")
            print(f"GPU memory: {self.gpu_memory_gb:.1f} GB")
        else:
            print("No GPU available, using CPU")

    def _set_cpu_defaults(self):
        self.gpu_name = "CPU"
        self.gpu_memory_gb = psutil.virtual_memory().total / (1024**3)  # Total RAM
        self.recommended_batch_sizes = {
            'train_saint': 5000,
            'val_saint': 256,
            'test_saint': 256,
            'neighbor_loader': 512,
            'eval_original': 1024
        }
        print(f"CPU detected with {self.gpu_memory_gb:.1f} GB RAM")
        print(f"CPU batch sizes set for memory efficiency")

    def _set_recommended_batch_sizes(self):
        if self.gpu_memory_gb >= 24:  
            self.recommended_batch_sizes = {
                'train_saint': 80000,
                'val_saint': 1024,
                'test_saint': 1024,
                'neighbor_loader': 16384,
                'eval_original': 12288
            }
        elif self.gpu_memory_gb >= 16: 
            self.recommended_batch_sizes = {
                'train_saint': 60000,
                'val_saint': 768,
                'test_saint': 768,
                'neighbor_loader': 8192,
                'eval_original': 8192
            }
        elif self.gpu_memory_gb >= 11: 
            self.recommended_batch_sizes = {
                'train_saint': 40000,
                'val_saint': 512,
                'test_saint': 512,
                'neighbor_loader': 4096,
                'eval_original': 4096
            }
        elif self.gpu_memory_gb >= 8:   
            self.recommended_batch_sizes = {
                'train_saint': 25000,
                'val_saint': 384,
                'test_saint': 384,
                'neighbor_loader': 2048,
                'eval_original': 2048
            }
        else:  
            self.recommended_batch_sizes = {
                'train_saint': 15000,
                'val_saint': 256,
                'test_saint': 256,
                'neighbor_loader': 1024,
                'eval_original': 1024
            }

        print(f"Recommended batch sizes for {self.gpu_memory_gb:.1f}GB GPU:")
        for key, value in self.recommended_batch_sizes.items():
            print(f"  {key}: {value:,}")

    def _setup_gpu_optimizations(self):
        if self.device.type == 'cuda':
            torch.backends.cudnn.benchmark = True
            try:
                if torch.cuda.get_device_capability(0)[0] >= 8:
                    torch.backends.cuda.matmul.allow_tf32 = True
                    torch.backends.cudnn.allow_tf32 = True
                    print("Enabled TensorFloat-32 for faster training on modern GPU")
            except Exception:
                pass 

    def get_batch_size(self, loader_type):
        return self.recommended_batch_sizes.get(loader_type, 512)

    def adaptive_batch_size(self, initial_batch_size, loader_type):
        if self.device.type == 'cpu':
            return min(initial_batch_size, 1024)  
        else:
            recommended = self.get_batch_size(loader_type)
            return min(initial_batch_size, recommended)

    def print_memory_usage(self, stage=""):
        if self.device.type == 'cuda':
            try:
                allocated = torch.cuda.memory_allocated() / (1024**3)
                reserved = torch.cuda.memory_reserved() / (1024**3)
                print(f"GPU Memory {stage}: {allocated:.1f}GB allocated, {reserved:.1f}GB reserved")
            except Exception:
                print(f"GPU Memory {stage}: Unable to read")
        else:
            ram_usage = psutil.virtual_memory().used / (1024**3)
            print(f"RAM Usage {stage}: {ram_usage:.1f}GB")

    def cleanup_memory(self):
        gc.collect()
        if self.device.type == 'cuda':
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass 

def get_method_subgraph_gpu_aware(graph, method_name, gpu_config, base_max_nodes=200000):
    if gpu_config.device.type == 'cuda':
        if gpu_config.gpu_memory_gb >= 24:
            max_nodes = base_max_nodes * 2     
        elif gpu_config.gpu_memory_gb >= 16:
            max_nodes = int(base_max_nodes * 1.5)  
        elif gpu_config.gpu_memory_gb >= 11:
            max_nodes = base_max_nodes          
        elif gpu_config.gpu_memory_gb >= 8:
            max_nodes = int(base_max_nodes * 0.75)  
        else:
            max_nodes = int(base_max_nodes * 0.5)  
    else:
        max_nodes = int(base_max_nodes * 0.25) 

    method_configs = {
        'Original': graph.num_nodes,
        'Edge Dropping': graph.num_nodes,
        'WIS': max_nodes,
        'UGS': max_nodes,
        'LV': graph.num_nodes,
        'SCAL-LV': max_nodes,
        'GCond': max_nodes // 2,
        'MCond': max_nodes // 4,
    }

    target_nodes = method_configs.get(method_name, max_nodes)
    print(f"[{method_name}] Target nodes: {target_nodes:,} (Device: {gpu_config.device.type}, Memory: {gpu_config.gpu_memory_gb:.1f}GB)")

    if target_nodes >= graph.num_nodes:
        return graph, torch.arange(graph.num_nodes)
    else:
        from main import sample_subgraph
        return sample_subgraph(graph, num_nodes=target_nodes)

def get_adaptive_saint_loader(graph, mask, gpu_config, loader_type='train_saint', **kwargs):
    batch_size = gpu_config.get_batch_size(loader_type)

    if 'batch_size' in kwargs:
        batch_size = min(kwargs['batch_size'], batch_size)

    if loader_type == 'train_saint':
        train_nodes = int(mask.sum())
        if train_nodes > 0:
            num_steps = max(5, min(30, train_nodes // batch_size))
        else:
            num_steps = 5
    else:
        num_steps = kwargs.get('num_steps', 10)

    print(f"Creating {loader_type} loader: batch_size={batch_size:,}, num_steps={num_steps}")

    from torch_geometric.loader import GraphSAINTNodeSampler
    if mask.dtype != torch.bool:
        mask = mask.bool()
    data = graph.clone()
    data.train_mask = mask

    return GraphSAINTNodeSampler(
        data,
        batch_size=batch_size,
        num_steps=num_steps,
        shuffle=(loader_type == 'train_saint'),
        num_workers=kwargs.get('num_workers', 0),
        sample_coverage=0,
    )

def train_with_gpu_monitoring(train_loader_or_data, model, optimizer, criterion,
                             gpu_config, device=None, gcn_cluster_mode=False,
                             progress=True, log_every=20):

    if device is None:
        device = gpu_config.device

    model.train()
    gpu_config.print_memory_usage("before training")

    if not hasattr(train_loader_or_data, '__iter__') or isinstance(train_loader_or_data, torch.Tensor):
        data = train_loader_or_data.to(device, non_blocking=(device.type == 'cuda'))
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = criterion(out[data.train_mask], data.y[data.train_mask].view(-1).long())
        loss.backward()
        optimizer.step()
        gpu_config.print_memory_usage("after full-batch")
        return float(loss.item())

    loader = train_loader_or_data
    total_loss = 0.0
    num_batches = 0
    successful_batches = 0
    oom_count = 0

    for bidx, batch in enumerate(loader, start=1):
        try:
            if isinstance(batch, (tuple, list)):
                batch = batch[0]
            batch = batch.to(device, non_blocking=(device.type == 'cuda'))

            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index)

            if gcn_cluster_mode:
                mask = getattr(batch, 'train_mask', None)
                if mask is None:
                    mask = torch.ones(batch.x.size(0), dtype=torch.bool, device=device)
                target = batch.y[mask].view(-1).long()
                logits = out[mask]
            else:
                try:
                    from utils.tvt import seed_positions_safe
                    pos = seed_positions_safe(batch, out_rows=out.size(0), device=device)
                    if pos.numel() == 0:
                        continue
                    logits = out.index_select(0, pos)
                    target = batch.y.index_select(0, pos).view(-1).long()
                except ImportError:
                    mask = torch.ones(batch.x.size(0), dtype=torch.bool, device=device)
                    target = batch.y[mask].view(-1).long()
                    logits = out[mask]

            if hasattr(batch, "node_norm"):
                try:
                    w = batch.node_norm.index_select(0, pos if not gcn_cluster_mode else mask).to(device)
                    per_sample = torch.nn.functional.cross_entropy(logits, target, reduction='none')
                    loss = (per_sample * w).sum() / (w.sum() + 1e-12)
                except:
                    loss = criterion(logits, target)
            else:
                loss = criterion(logits, target)

            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            num_batches += 1
            successful_batches += 1

            if bidx % log_every == 0:
                if gpu_config.device.type == 'cuda':
                    try:
                        allocated = torch.cuda.memory_allocated() / (1024**3)
                        print(f"[train] batch {bidx} | loss={loss.item():.4f} | "
                              f"GPU: {allocated:.1f}GB | OOMs: {oom_count}")
                    except:
                        print(f"[train] batch {bidx} | loss={loss.item():.4f}")
                else:
                    print(f"[train] batch {bidx} | loss={loss.item():.4f}")

            del batch, out, logits, target, loss

        except RuntimeError as e:
            if 'out of memory' in str(e).lower():
                oom_count += 1
                print(f"[WARN] OOM in training batch {bidx}, cleaning up... (total OOMs: {oom_count})")

                for var_name in ['batch', 'out', 'logits', 'target', 'loss']:
                    if var_name in locals():
                        del locals()[var_name]

                gpu_config.cleanup_memory()

                continue
            else:
                raise
        except Exception as e:
            print(f"[WARN] Training batch {bidx} failed: {e}")
            continue

        if gpu_config.device.type == 'cuda' and bidx % 50 == 0:
            try:
                torch.cuda.empty_cache()
            except:
                pass

    gpu_config.print_memory_usage("after training")

    avg_loss = total_loss / max(num_batches, 1)
    success_rate = successful_batches / max(bidx, 1) if 'bidx' in locals() else 1.0

    print(f"Training completed: {successful_batches} successful batches "
          f"({success_rate:.1%}), {oom_count} OOMs")

    return avg_loss