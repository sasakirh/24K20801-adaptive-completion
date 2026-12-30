"""Initial completion (IPMS), local completion with three partitions, and the proposed method (Algorithms 1 and 2)."""
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np
import torch

from . import partition as pt

DELTA = 1e-2                                   # shrinkage coefficient
T0, ETA0 = 1000, 1.01                          # initial completion: iterations, threshold decay
T_END, ETA = 400, float(np.exp(np.log(1e4) / 1000))   # local completion: iterations, threshold decay
B_MAX, B_AUX, B_KMEANS = 5, 30, 40             # limits on the centre updates
ZETA, ZETA0 = 1e-12, 1e-30
SIZES = [1, 5, 9, 17, 33, 61, 129, 257, 513, 1025, 2049, 4097, 1 << 30]   # clusters of similar size are shrunk together
POOL = ThreadPoolExecutor(4)


def sync(x):
    if x.is_cuda:
        torch.cuda.synchronize()


# ---- one shrinkage step on every cluster ----
def groups(lab, k):
    """Column indices of the clusters, padded to a common width within each range of sizes."""
    order = torch.argsort(lab)
    counts = torch.bincount(lab, minlength=k)
    starts = torch.cumsum(counts, 0) - counts
    sizes = counts.cpu().numpy()
    out = []
    for lo, hi in zip(SIZES[:-1], SIZES[1:]):
        ids = np.flatnonzero((sizes >= lo) & (sizes < hi))
        if ids.size:
            pos = torch.arange(int(sizes[ids].max()), device=lab.device)
            ids = torch.as_tensor(ids, device=lab.device)
            valid = pos < counts[ids, None]
            at = torch.where(valid, starts[ids, None] + pos, 0)
            out.append((torch.where(valid, order[at], 0), valid))
    return out


def eigh(G):
    """Batched eigendecomposition; matrices larger than 32 x 32 are solved on the CPU, which is faster."""
    if G.is_cuda and G.shape[1] <= 32:
        return torch.linalg.eigh(G)
    C = G.cpu()
    if len(C) < 8:
        w, V = torch.linalg.eigh(C)
    else:
        parts = list(POOL.map(torch.linalg.eigh, torch.tensor_split(C, 4)))
        w, V = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    return w.to(G.device), V.to(G.device)


def shrink(X, missing, plan, alpha):
    """In every cluster, reduce the singular values below alpha * s_1 by DELTA * s_r, where s_r is the smallest one
    not below that threshold, and update the missing entries only."""
    M = X.shape[0]
    for cols, valid in plan:
        B = X[:, cols].permute(1, 0, 2) * valid[:, None, :]
        small = cols.shape[1] <= M
        w, V = eigh(B.transpose(1, 2) @ B if small else B @ B.transpose(1, 2))
        s, V = w.flip(1).clamp(min=0).sqrt(), V.flip(2)
        r = (s >= alpha * s[:, :1]).sum(1).clamp(min=1)
        cut = DELTA * s.gather(1, (r - 1)[:, None])
        new = torch.where(torch.arange(s.shape[1], device=X.device)[None] < r[:, None], s, (s - cut).clamp(min=0))
        f = torch.where(s > 0, (s - new) / s.clamp(min=1e-300), torch.zeros_like(s))
        D = (B @ (V * f[:, None, :])) @ V.transpose(1, 2) if small else (V * f[:, None, :]) @ (V.transpose(1, 2) @ B)
        c = cols[valid]
        X[:, c] = X[:, c] - D.permute(1, 0, 2)[:, valid] * missing[:, c]
    return X


def initial(x, obs, device):
    """IPMS from the zero-filled matrix. x and obs are (rows, columns) arrays."""
    X = torch.as_tensor(np.where(obs, x, 0.), device=device, dtype=torch.float64)
    missing = torch.as_tensor(~obs, device=device, dtype=torch.float64)
    plan, alpha = groups(torch.zeros(X.shape[1], dtype=torch.long, device=device), 1), 1.
    for _ in range(T0):
        alpha /= ETA0
        shrink(X, missing, plan, alpha)
    return X


# ---- clustering of the columns (single precision) ----
def sqdist(P, C):
    return ((P * P).sum(1)[:, None] - 2 * P @ C.T + (C * C).sum(1)[None]).clamp(min=0)


def assign(P, C):
    return sqdist(P, C).argmin(1)


def boundary_weight(P, earlier):
    """(a1 / a2)^2 for the two smallest squared distances a1 <= a2 to the earlier centres."""
    a = torch.topk(sqdist(P, earlier), 2, dim=1, largest=False).values
    return (a[:, 0] / a[:, 1].clamp(min=ZETA0)) ** 2


def lloyd(P, C, w, steps):
    lab = assign(P, C)
    for _ in range(steps):
        total = torch.zeros(len(C), device=P.device).index_add_(0, lab, w)
        S = torch.zeros_like(C).index_add_(0, lab, P * w[:, None])
        C = torch.where(total[:, None] > ZETA, S / total.clamp(min=ZETA)[:, None], C)
        new = assign(P, C)
        if bool((new == lab).all()):
            break
        lab = new
    return C, lab


def weighted_seeds(P, w, k, seed):
    """k-means++ seeding with weights."""
    g = torch.Generator().manual_seed(int(seed) % 2**31)
    idx = [torch.multinomial((w / w.sum()).double().cpu(), 1, generator=g).item()]
    near = ((P - P[idx[0]]) ** 2).sum(1)
    for _ in range(k - 1):
        p = (w * near).double().cpu()
        idx.append(torch.multinomial(p / p.sum(), 1, generator=g).item())
        near = torch.minimum(near, ((P - P[idx[-1]]) ** 2).sum(1))
    return P[torch.as_tensor(idx, device=P.device)].clone()


def kmeans(X, k, seed):
    """Unweighted k-means++ and at most 40 updates; an empty cluster takes the farthest column. Returns labels."""
    g = torch.Generator().manual_seed(seed)
    P = X.T.float()
    n, sq = len(P), (P * P).sum(1)
    idx = [int(torch.randint(n, (1,), generator=g))]
    near = ((P - P[idx[0]]) ** 2).sum(1)
    for _ in range(1, k):
        idx.append(int(torch.multinomial((near / near.sum()).cpu().double(), 1, generator=g)))
        near = torch.minimum(near, ((P - P[idx[-1]]) ** 2).sum(1))
    C, lab = P[idx].clone(), None
    for _ in range(B_KMEANS):
        D = sq[:, None] - 2 * P @ C.T + (C * C).sum(1)[None]
        new = D.argmin(1)
        count = torch.bincount(new, minlength=k)
        if bool((count == 0).any()):
            far = D.gather(1, new[:, None])[:, 0].clone()
            for i in torch.nonzero(count == 0)[:, 0].tolist():
                j = int(far.argmax())
                new[j], far[j] = i, -1
            count = torch.bincount(new, minlength=k)
        if lab is not None and bool((new == lab).all()):
            break
        lab = new
        one = torch.zeros(n, k, device=P.device)
        one[torch.arange(n, device=P.device), lab] = 1.
        C = (one.T @ P) / count[:, None].clamp(min=1)
    return lab


def means(P, lab, k):
    count = torch.bincount(lab, minlength=k).float()
    return torch.zeros(k, P.shape[1], device=P.device).index_add_(0, lab, P) / count.clamp(min=1)[:, None]


# ---- local completion ----
class Local:
    """State of the local completion: matrix, threshold and the centres of the three partitions.
    aux = "boundary": auxiliary partitions with the boundary weights (proposed)
          "plain":    the same number of clusters, all weights one
          "unequal":  k, floor(1.5 k) and 2k clusters without weights"""

    def __init__(self, X, obs, seed, aux="boundary"):
        self.X, self.seed, self.aux, self.alpha = X.clone(), seed, aux, 1.
        self.missing = torch.as_tensor(~obs, device=X.device, dtype=X.dtype)

    def copy(self):
        new = object.__new__(Local)
        new.__dict__.update(self.__dict__, X=self.X.clone(), centres=list(self.centres))
        return new

    def restart(self, parts):
        """Main centres are the cluster means; the auxiliary centres are rebuilt from the current matrix."""
        z = self.X.cpu().numpy()
        C = np.stack([z[:, ix].mean(axis=1) for ix in parts])
        self._build(torch.as_tensor(C, device=self.X.device, dtype=torch.float32))

    def restart_kmeans(self, k):
        self._build(means(self.X.T.float(), kmeans(self.X, k, self.seed + k), k))

    def _build(self, main):
        self.k, self.centres = len(main), [main]
        if self.k == 1:
            return
        P = self.X.T.float()
        for j in (1, 2):
            if self.aux == "unequal":
                n = (int(1.5 * self.k), 2 * self.k)[j - 1]
                self.centres.append(means(P, kmeans(self.X, n, self.seed + n), n))
            else:
                w = self._weight(P, j)
                C = weighted_seeds(P, w, self.k, self.seed + self.k + 7919 * j)
                self.centres.append(lloyd(P, C, w, B_AUX)[0])

    def _weight(self, P, level):
        if level == 0 or self.aux != "boundary":
            return torch.ones(len(P), device=P.device)
        return boundary_weight(P, torch.cat(self.centres[:level]))

    def advance(self, steps):
        for _ in range(steps):
            self.alpha /= ETA
            for level in range(3):
                if self.k == 1:
                    lab, n = torch.zeros(self.X.shape[1], dtype=torch.long, device=self.X.device), 1
                else:
                    P = self.X.T.float()
                    self.centres[level], lab = lloyd(P, self.centres[level], self._weight(P, level), B_MAX)
                    n = len(self.centres[level])
                shrink(self.X, self.missing, groups(lab, n), self.alpha)

    def parts(self):
        """Nonempty clusters of the main partition."""
        if self.k == 1:
            return [np.arange(self.X.shape[1])]
        return pt.clusters(assign(self.X.T.float(), self.centres[0]).cpu().numpy())


def complete(X, x, obs, q, seed, every=50, start="one", aux="boundary", criterion="predicted", on_review=None):
    """Proposed method after the initial completion X (Algorithm 2). Only the observed entries of x are used.
    info["seconds"] is the time of the local completion, without the initial completion.
    every: iterations between reviews. start: "one" (all columns in one cluster) or "fine" (split without the criterion).
    criterion: "predicted" (J) or "squares" (within-cluster sum of squares)."""
    sync(X)
    begin = time.perf_counter()
    cost = pt.Cost(obs, x, q, criterion)
    z = X.cpu().numpy()
    everything = [np.arange(X.shape[1])]
    if start == "one":
        parts, _ = pt.revise(z, everything, cost)
    else:
        parts = pt.fine_partition(z, q)
    state = Local(X, obs, seed, aux)
    state.restart(parts)
    k0, history = len(parts), []
    for t in range(every, T_END, every):
        state.advance(every)
        old = state.parts()
        new, ops = pt.revise(state.X.cpu().numpy(), old, cost)
        if on_review:
            on_review(t, state, old, new, cost)
        history.append(dict(t=t, before=len(old), k=len(new), **ops))
        state.restart(new)
    state.advance(T_END - (history[-1]["t"] if history else 0))
    sync(X)
    return state.X, dict(k=state.k, k_start=k0, history=history, seconds=time.perf_counter() - begin)


def complete_fixed(X, obs, k, seed):
    """Local completion with a fixed number of clusters, and its time without the initial completion."""
    sync(X)
    begin = time.perf_counter()
    state = Local(X, obs, seed)
    state.restart_kmeans(k)
    state.advance(T_END)
    sync(X)
    return state.X, time.perf_counter() - begin
