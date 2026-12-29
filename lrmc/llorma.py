"""LLORMA (Lee, Kim, Lebanon, Singer and Bengio, JMLR 17(15), 2016), written from the paper (parallel version, Algorithm 1).
Local models are weighted regularized factorizations with an Epanechnikov kernel on the angle between the factors of a
global model. They are fitted by weighted alternating least squares instead of the gradient descent of the paper."""
import math

import numpy as np
import torch

T, EPS, DT = 100, 1e-4, torch.float32
# global ranks, global regularization, kernels ("rc": rows and columns, "c": columns), widths, local ranks,
# local regularization, numbers of anchors, and how many settings are tried with all numbers of anchors
GRIDS = {
    "synthetic": ([10, 20, 30], [3, 10, 30], ["rc", "c"], [.8, 1.2, 1.6], [5, 10, 20], [.1, .3, 1], [10, 25, 50, 100], 2),
    "channel": ([20, 40, 60], [3, 10, 30], ["c"], [.5, .65, .8, 1], [20, 40, 60, 80], [.1, .3, 1], [100, 200, 400], 3),
    "objects": ([40, 60, 80, 100], [3, 5, 10], ["rc", "c"], [.8, 1, 1.2, 1.4], [40, 60, 80], [.03, .1, .3, 1], [50, 100, 200], 2),
    "pose": ([10, 20, 30], [1, 3, 5, 10], ["rc", "c"], [.8, 1, 1.2, 1.4], [20], [.1, .3, 1], [50, 100, 200], 2),
    "clothing": ([40, 80, 120], [3, 10, 30], ["c"], [.6, .8, 1, 1.2], [20, 40, 60], [.1, .3, 1], [100, 200, 400, 800], 2)}


def half_step(weight, weighted, f, lam):
    """Solve (sum_j w_ij f_j f_j' + lam I) u_i = sum_j w_ij m_ij f_j for every row i."""
    r = f.shape[1]
    a, b = torch.triu_indices(r, r, device=f.device)
    packed = (weight @ (f[:, a] * f[:, b])).double()
    G = torch.zeros(len(packed), r, r, dtype=torch.float64, device=f.device)
    G[:, a, b] = packed
    G[:, b, a] = packed
    G += lam * torch.eye(r, dtype=torch.float64, device=f.device)
    return torch.linalg.solve(G, (weighted @ f).double().unsqueeze(-1)).squeeze(-1).to(f.dtype)


def factorize(target, weight, r, lam, seed):
    g = torch.Generator().manual_seed(seed)
    v = (torch.randn(target.shape[1], r, generator=g, dtype=DT) / math.sqrt(r)).to(target.device)
    weighted, weight_t = weight * target, weight.T.contiguous()
    weighted_t, last = weighted.T.contiguous(), None
    for _ in range(T):
        u = half_step(weight, weighted, v, lam)
        v = half_step(weight_t, weighted_t, u, lam)
        loss = float((weight * (u @ v.T - target).square()).sum() + lam * (u.square().sum() + v.square().sum()))
        if last is not None and last - loss <= EPS * last:
            break
        last = loss
    return u, v


def kernel(f, anchor, width):
    unit = f / f.norm(dim=1, keepdim=True).clamp_min(1e-12)
    d = torch.acos((unit @ unit[anchor]).clamp(-1, 1)) * (2 / math.pi)       # angle scaled to [0, 2]
    return (.75 * (1 - (d / width).square())).clamp_min(0)


def anchors(obs, count, seed):
    rows, cols = np.nonzero(obs)
    at = np.random.default_rng(seed).choice(len(rows), count, replace=False)
    return list(zip(rows[at].tolist(), cols[at].tolist()))


def average(target, mask, u, v, points, kind, width, r, lam, seed, counts):
    """Weighted average of the local models for each number of anchors in counts; the global model where none applies."""
    top, bottom, out = torch.zeros_like(target), torch.zeros_like(target), {}
    for i, (a, b) in enumerate(points[:max(counts)], 1):
        kr = kernel(u, a, width) if kind == "rc" else torch.ones(len(target), dtype=DT, device=target.device)
        kc = kernel(v, b, width)
        rows, cols = torch.nonzero(kr > 0)[:, 0], torch.nonzero(kc > 0)[:, 0]
        w = kr[rows, None] * kc[None, cols]
        p, s = factorize(target[rows][:, cols], w * mask[rows][:, cols], r, lam, seed + i)
        top[rows[:, None], cols[None]] += w * (p @ s.T)
        bottom[rows[:, None], cols[None]] += w
        if i in counts:
            out[i] = torch.where(bottom > 0, top / bottom.clamp_min(1e-30), u @ v.T).cpu().numpy().astype(float)
    return out


def complete(x, xv, obs, hold, grid, seed, error, device):
    """x, xv: normalized with all observed / with the training entries. error(x, z, where) scores a completion."""
    ranks, lams, kinds, widths, local_ranks, local_lams, sizes, best_of = grid
    put = lambda a: torch.as_tensor(a, dtype=DT, device=device)
    train = obs & ~hold
    target, mask = put(xv), put(train)
    best = None
    for lam in lams:
        for r in ranks:
            u, v = factorize(target, mask, r, lam, seed)
            e = error(xv, (u @ v.T).cpu().numpy().astype(float), hold)
            if best is None or e < best[0]:
                best = e, r, lam, u, v
    _, r0, lam0, u, v = best
    points, score = anchors(train, sizes[-1], seed), {}

    def evaluate(setting, counts):
        for n, z in average(target, mask, u, v, points, *setting, seed, counts).items():
            score[(*setting, n)] = error(xv, z, hold)

    settings = [(kind, h, r, lam) for kind in kinds for h in widths for r in local_ranks for lam in local_lams]
    for s in settings:
        evaluate(s, sizes[:1])
    ranked = sorted(settings, key=lambda s: score[(*s, sizes[0])])
    for s in dict.fromkeys(ranked[:best_of] + [next(s for s in ranked if s[0] == kind) for kind in kinds]):
        evaluate(s, sizes)
    *setting, n = min(score, key=score.get)
    target, mask = put(x), put(obs)
    u, v = factorize(target, mask, r0, lam0, seed)
    z = average(target, mask, u, v, anchors(obs, n, seed), *setting, seed, [n])[n]
    return z, dict(selected=[*setting, n], selected_global=[r0, lam0])
