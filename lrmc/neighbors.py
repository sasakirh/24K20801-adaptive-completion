"""Nearest neighbours (NN) and two-sided nearest neighbours (TS-NN; Sadhukhan, Paul and Dwivedi, AISTATS 2025, Sec. 3).
Distances are mean squared differences over the jointly observed entries. Settings are chosen on held-out entries."""
import numpy as np
import torch

RADII = (.05, .2, 1.5, 5., 10.)        # percentiles of the pairwise distances
COLUMNS = (1, 4, 16, 64)
PAIRS = 1000000


def row_distances(y, w):
    both = w @ w.T
    sq = y.square() @ w.T
    d = (sq + sq.T - 2 * (y @ y.T)).clamp_min_(0) / both.clamp_min(1)
    d.masked_fill_(both == 0, float("inf"))
    return d.fill_diagonal_(0)


def column_blocks(y, w):
    """Distances from 1024 columns at a time to all columns."""
    y2 = y.square()
    for lo in range(0, y.shape[1], 1024):
        s = slice(lo, lo + 1024)
        both = w[:, s].T @ w
        d = (y2[:, s].T @ w + w[:, s].T @ y2 - 2 * (y[:, s].T @ y)).clamp_min_(0)
        d /= both.clamp_min(1)
        d.masked_fill_(both == 0, float("inf"))
        d[:, s].fill_diagonal_(0)
        yield s, d


def thresholds(values, percentiles):
    values = values[torch.isfinite(values)].cpu().numpy()
    return dict(zip(percentiles, np.percentile(values, percentiles)))


def row_thresholds(d, percentiles):
    return thresholds(d[~torch.eye(len(d), device=d.device, dtype=torch.bool)], percentiles)


def column_thresholds(y, w, percentiles):
    """From one million random pairs (there are always more pairs than that here)."""
    n = y.shape[1]
    g = torch.Generator(device=y.device).manual_seed(126)
    a, b = torch.randint(n, (2, PAIRS), device=y.device, generator=g)
    v = torch.empty(PAIRS, device=y.device, dtype=y.dtype)
    for s, d in column_blocks(y, w):
        i = (a >= s.start) & (a < s.stop)
        v[i] = d[a[i] - s.start, b[i]]
    return thresholds(v[a != b], percentiles)


def errors(method, x, train, query, settings, device):
    """Relative squared error on the queried entries for every setting; the last completion is returned too."""
    put = lambda a: torch.as_tensor(np.where(a[1], a[0], 0.), device=device, dtype=torch.float64)
    y, truth = put((x, train)), put((x, query))
    w = torch.as_tensor(train, device=device, dtype=torch.float64)
    ask = torch.as_tensor(query, device=device)
    loss = {k: y.new_zeros(()) for k in settings}
    out = y.clone()
    if method == "tsnn":
        rows, cols = sorted({r for r, _ in settings}), sorted({c for _, c in settings})
        d = row_distances(y, w)
        rr, cr = row_thresholds(d, rows), column_thresholds(y, w, cols)
        near = {r: (d <= rr[r]).to(y.dtype) for r in rows}
        fallback = y.sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1)    # no observed neighbour: row mean
    for s, d in column_blocks(y, w):
        if method == "tsnn":
            for c in cols:
                A = (d.T <= cr[c]).to(y.dtype)
                sy, sw = y @ A, w @ A
                for r in rows:
                    if (r, c) in loss:
                        count = near[r] @ sw
                        p = torch.where(count > 0, (near[r] @ sy) / count.clamp_min(1), fallback)
                        loss[r, c] += ((p - truth[:, s]).square() * ask[:, s]).sum()
                        out[:, s] = torch.where(ask[:, s], p, out[:, s])
            continue
        d[:, s].fill_diagonal_(float("inf"))
        for i in range(len(y)):
            j = ask[i, s].nonzero().flatten()
            if len(j):
                v, at = d[j].masked_fill(w[i] == 0, float("inf")).topk(max(COLUMNS), largest=False, sorted=True)
                ok = v.isfinite()
                p = torch.where(ok, y[i, at], 0.).cumsum(1) / ok.cumsum(1).clamp_min(1)
                for k in settings:
                    loss[k] += (p[:, k - 1] - truth[i, s][j]).square().sum()
                    out[i, s.start + j] = p[:, k - 1]
    den = truth.square().sum()
    return {k: float(v / den) for k, v in loss.items()}, out.cpu().numpy()


def complete(method, x, xv, obs, hold, device):
    """x, xv: matrix centred with all observed entries / with the training entries only."""
    grid = [(r, c) for c in RADII for r in RADII] if method == "tsnn" else list(COLUMNS)
    score, _ = errors(method, xv, obs & ~hold, hold, grid, device)
    best = min(score, key=score.get)
    return errors(method, x, obs, ~obs, [best], device)[1], dict(selected=best)
