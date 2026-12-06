"""Build the spectrum condition and pack molecular graphs for inference."""
import torch


def condition(row, mode='hc', formula=True, annotations='full', metadata=False):
    """生成器只获得本字典；没有 smiles/graph/真实片段数/隐藏分子式。"""
    result = {'h_peaks': row.get('h_peaks', []) if mode in ('h', 'hc') else [],
              'c_peaks': row.get('c_peaks', []) if mode in ('c', 'hc') else [],
              'formula_counts': row['formula_counts'] if formula else None}
    for k in ('h', 'c'):
        result[k + '_solvent'] = row.get(k + '_solvent') if metadata and result[k + '_peaks'] else None
        result[k + '_mhz'] = row.get(k + '_mhz') if metadata and result[k + '_peaks'] else None
        if annotations == 'shift':
            result[k + '_peaks'] = [dict(p, integral=None, mult=None, j=None, lo=None, hi=None)
                                    for p in result[k + '_peaks']]
    return result


def pack_graphs(graphs, device):
    xs, edges, orders, owner, offsets = [], [], [], [], []
    offset = 0
    for i, g in enumerate(graphs):
        offsets.append(offset)
        xs.extend(g['x']); owner.extend([i] * len(g['x']))
        for u, v, order in g['edges']:
            edges.extend([[offset+u, offset+v], [offset+v, offset+u]])
            orders.extend([order, order])
        offset += len(g['x'])
    return (torch.tensor(xs, dtype=torch.float32, device=device),
            torch.tensor(edges, dtype=torch.long, device=device).reshape(-1, 2).T,
            torch.tensor(orders, dtype=torch.long, device=device),
            torch.tensor(owner, dtype=torch.long, device=device), offsets)


def padded_tokens(flat, lengths):
    n = max(1, max(lengths, default=0))
    x = flat.new_zeros((len(lengths), n, flat.shape[-1]))
    mask = torch.zeros((len(lengths), n), dtype=torch.bool, device=flat.device)
    start = 0
    for i, k in enumerate(lengths):
        x[i, :k] = flat[start:start+k]; mask[i, :k] = True
        start += k
    return x, mask
