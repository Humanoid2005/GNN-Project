"""Per-layer over-smoothing measures, on the nodes of the test timesteps.

    mad_neighbour  1 - mean cosine similarity over edges (MAD, Chen et al., 2020)
    mad_global     1 - mean cosine over random same-timestep node pairs
    mad_class      1 - mean cosine over random (illicit, licit) pairs
    rel_norm       mean ||h|| relative to the input features
    spread         E||h - mean_t(h)||^2 / E||h||^2 (mean_t: mean of the node's timestep); 0 = collapse
    dirichlet      edge Dirichlet energy divided by the spread; ~2 for unrelated neighbours, 0 when they merge
    class_sep      ||mean(illicit) - mean(licit)|| / within-class std

MAD alone misleads after ReLU (non-negative vectors have high cosine anyway), hence the centred
measures. Pairs are drawn with a private generator, so training is unaffected.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch_geometric.data import Data


def _pairs_same_group(group: torch.Tensor, n: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """n random pairs (a, b), a != b, with group[a] == group[b]; indices into `group`."""
    order = torch.argsort(group, stable=True)
    sizes = torch.bincount(group)
    starts = torch.cumsum(sizes, 0) - sizes
    a = torch.randint(0, len(group), (n,), generator=g)
    ga = group[a]
    b = starts[ga] + (torch.rand(n, generator=g) * sizes[ga]).long().clamp(max=sizes[ga] - 1)
    b = order[b]
    keep = a != b
    return a[keep], b[keep]


@torch.no_grad()
def layer_stats(hs: list[torch.Tensor], data: Data, num_pairs: int = 50_000) -> list[dict]:
    g = torch.Generator().manual_seed(0)
    t = data.timestep
    nodes = torch.where((t >= int(t[data.test_mask].min())) & (t <= int(t[data.test_mask].max())))[0]
    pos = torch.full((data.num_nodes,), -1, dtype=torch.long)
    pos[nodes] = torch.arange(len(nodes))
    src, dst = data.edge_index
    e = (pos[src] >= 0) & (pos[dst] >= 0) & (src != dst)
    es, ed = pos[src[e]], pos[dst[e]]
    ra, rb = _pairs_same_group(t[nodes] - t[nodes].min(), num_pairs, g)
    y = data.y[nodes]
    ill, lic = torch.where((y == 1) & data.test_mask[nodes])[0], torch.where((y == 0) & data.test_mask[nodes])[0]
    ca = ill[torch.randint(0, len(ill), (num_pairs,), generator=g)]
    cb = lic[torch.randint(0, len(lic), (num_pairs,), generator=g)]

    def mcos(h, a, b):
        return float(F.cosine_similarity(h[a.to(h.device)], h[b.to(h.device)], dim=1, eps=1e-8).mean())

    ts = t[nodes] - t[nodes].min()
    nts = int(ts.max()) + 1
    out, norm0 = [], None
    for layer, h in enumerate(hs):
        h = h[nodes.to(h.device)].float()
        norm = float(h.norm(dim=1).mean())
        norm0 = norm0 or norm
        tsd = ts.to(h.device)
        cnt = torch.bincount(tsd, minlength=nts).clamp(min=1).unsqueeze(1).float()
        mu = torch.zeros(nts, h.size(1), device=h.device).index_add_(0, tsd, h) / cnt
        hc = h - mu[tsd]
        var = float((hc**2).sum(1).mean())
        esd, edd = es.to(h.device), ed.to(h.device)
        dir_e = float(((h[esd] - h[edd]) ** 2).sum(1).mean()) if len(es) else float("nan")
        hi, hl = h[ill.to(h.device)], h[lic.to(h.device)]
        within = 0.5 * (float(((hi - hi.mean(0)) ** 2).sum(1).mean()) + float(((hl - hl.mean(0)) ** 2).sum(1).mean()))
        out.append(
            {
                "layer": layer,
                "mad_neighbour": 1 - mcos(h, es, ed),
                "mad_global": 1 - mcos(h, ra, rb),
                "mad_class": 1 - mcos(h, ca, cb),
                "rel_norm": norm / norm0,
                "spread": var / max(float((h**2).sum(1).mean()), 1e-12),
                "dirichlet": dir_e / max(var, 1e-12),
                "class_sep": float((hi.mean(0) - hl.mean(0)).norm()) / max(within, 1e-12) ** 0.5,
            }
        )
    return out
