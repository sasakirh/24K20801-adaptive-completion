"""Predicted completion error of a partition and its revision by merging and splitting (Algorithm 1)."""
import numpy as np
from scipy.spatial.distance import cdist

N0 = 8                 # smallest cluster after a split
PASSES = 10            # split passes in one revision
NEIGHBOURS = 3         # merge candidates per cluster
B_SPLIT = 5            # centre updates in one split
EPS0 = 1e-8            # floor of the predicted error, relative to the mean square of the observed entries


def clusters(labels):
    order = np.argsort(labels, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(labels[order])) + 1)


def predicted_error(block, q):
    """min_r R_r / ((1 - FR)(1 - q FR)) with FR = p(n, r) / (q M n). Mean square if no rank has FR < 1."""
    M, n = block.shape
    r = np.arange(max(min(M - 1, n - 2) + 1, 0))
    fr = np.where(r == 0, M, r * (M + n - r) + M - r) / (q * M * n)
    ok = fr < 1
    if not ok.any():
        return float(np.square(block).mean())
    s = np.linalg.svd(block - block.mean(axis=1, keepdims=True), compute_uv=False)
    residual = np.cumsum(np.square(s[::-1]))[::-1][r] / (M * n)
    with np.errstate(divide="ignore"):
        return float(np.where(ok, residual / ((1 - fr) * (1 - q * fr)), np.inf).min())


class Cost:
    """Contribution T(C) of one cluster to the criterion J."""

    def __init__(self, obs, x, q, criterion="predicted"):
        self.missing, self.q, self.criterion = (~obs).sum(0), q, criterion
        self.floor = EPS0 * float(np.square(x[obs]).mean())

    def __call__(self, z, ix):
        block = z[:, ix]
        if self.criterion == "squares":
            return float(np.square(block - block.mean(axis=1, keepdims=True)).sum())
        m = float(self.missing[ix].sum())
        return max(m * predicted_error(block, self.q), self.floor * m)

    def total(self, z, parts):
        return float(sum(self(z, ix) for ix in parts))


def split2(block):
    """Two-way split: sign of the first principal coordinate, then centre updates. Returns a mask of the first part."""
    _, _, vt = np.linalg.svd(block - block.mean(axis=1, keepdims=True), full_matrices=False)
    lab = vt[0] > 0
    for _ in range(B_SPLIT):
        if lab.all() or not lab.any():
            break
        a, b = block[:, lab].mean(axis=1, keepdims=True), block[:, ~lab].mean(axis=1, keepdims=True)
        new = np.square(block - a).sum(axis=0) < np.square(block - b).sum(axis=0)
        if (new == lab).all():
            break
        lab = new
    return lab


def merge(z, parts, costs, cost):
    k = len(parts)
    centres = np.stack([z[:, ix].mean(axis=1) for ix in parts])
    dist = cdist(centres, centres, "sqeuclidean")
    np.fill_diagonal(dist, np.inf)
    near = np.argsort(dist, axis=1)[:, :min(NEIGHBOURS, k - 1)]
    moves = []
    for i, j in sorted({tuple(sorted((i, int(j)))) for i in range(k) for j in near[i]}):
        both = np.concatenate((parts[i], parts[j]))
        c = cost(z, both)
        gain = costs[i] + costs[j] - c
        if gain > 0:
            moves.append((gain, i, j, both, c))
    used, new = set(), []
    for _, i, j, both, c in sorted(moves, key=lambda m: -m[0]):
        if i not in used and j not in used:
            used.update((i, j))
            new.append((both, c))
    n = len(new)
    new += [(parts[i], costs[i]) for i in range(k) if i not in used]
    return [p for p, _ in new], [c for _, c in new], n


def revise(z, parts, cost):
    """Merge once over the neighbouring pairs, then split until nothing changes. Returns the clusters and the counts."""
    costs, merged, split = [cost(z, ix) for ix in parts], 0, 0
    if len(parts) > 1:
        parts, costs, merged = merge(z, parts, costs, cost)
    todo = [True] * len(parts)                 # a cluster that was not split is not examined again
    for _ in range(PASSES):
        new, new_costs, new_todo, n = [], [], [], 0
        for ix, c, look in zip(parts, costs, todo):
            pair = None
            if look and len(ix) >= 2 * N0:
                a = split2(z[:, ix])
                if min(a.sum(), (~a).sum()) >= N0:
                    pair = [(p, cost(z, p)) for p in (ix[a], ix[~a])]
            if pair and c - (pair[0][1] + pair[1][1]) > 0:
                n += 1
                for p, v in pair:
                    new.append(p), new_costs.append(v), new_todo.append(True)
            else:
                new.append(ix), new_costs.append(c), new_todo.append(False)
        if not n:
            break
        parts, costs, todo, split = new, new_costs, new_todo, split + n
    return parts, dict(merged=merged, split=split)


def fine_partition(z, q):
    """Split all columns as long as both halves have enough observations for a rank-one model (alternative start)."""
    M, n = z.shape
    least = max(N0, int(np.ceil(2. * (2 * (M - 1)) / max(q * M - 2., 1.))))
    queue, out = [np.arange(n)], []
    while queue:
        ix = queue.pop()
        if len(ix) >= 2 * least:
            a = split2(z[:, ix])
            if min(a.sum(), (~a).sum()) >= least:
                queue += [ix[a], ix[~a]]
                continue
        out.append(ix)
    return out
