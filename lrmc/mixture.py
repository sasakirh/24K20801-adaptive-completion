"""Gaussian mixtures fitted to incomplete columns by EM on the likelihood of the observed entries.
Covariances: "diag", "full", or "ppca" (W W' + s I with r columns). Every eigenvalue is bounded below by lo, and each
M-step is the exact maximiser under that bound. Double precision throughout."""
from math import log, pi

import torch

DROP = 1e-14           # smaller memberships are skipped in the M-step
BLOCK = 2.5e8          # numbers per block, limits the memory
BIG = 1e200            # corner of a bordered matrix; it never enters the entries that are used
FORMS = (("ppca", 1), ("ppca", 2), ("ppca", 4), ("ppca", 8), ("ppca", 16), ("diag", 0), ("full", 0))


def parameters(kind, K, M, r=0):
    return K - 1 + K * M + K * {"diag": M, "full": M * (M + 1) // 2, "ppca": M * r - r * (r - 1) // 2 + 1}[kind]


class Mixture:
    """X: columns as rows (N x M), zeros at the missing entries. O: 1 where observed."""

    def __init__(self, X, O, kind, r, lo):
        self.X, self.O, self.kind, self.r, self.lo = X, O, kind, r, lo
        self.N, self.M = X.shape
        self.X2, self.n = X * X, O.sum(1)
        self.smallest = float("inf")                         # smallest eigenvalue met before the bound is applied
        if kind == "full":                                   # columns with equally many observations share a block
            self.count = self.n.long()
            self.idx = torch.argsort(1 - O, dim=1, stable=True)
            self.groups = [(int(n), torch.nonzero(self.count == n)[:, 0]) for n in self.count.unique().tolist()]

    def clip(self, s):
        self.smallest = min(self.smallest, float(s.min()))
        return s.clamp_min(self.lo)

    def start(self, Z, lab, K):
        """Moments of the clusters of the initially completed columns Z."""
        M, r = self.M, self.r
        cnt = torch.bincount(lab, minlength=K).to(Z.dtype)
        self.lpi = torch.log(cnt / self.N)
        self.mu = torch.zeros(K, M, dtype=Z.dtype, device=Z.device).index_add_(0, lab, Z) / cnt[:, None]
        D = Z - self.mu[lab]
        if self.kind == "diag":
            self.s = self.clip(torch.zeros_like(self.mu).index_add_(0, lab, D * D) / cnt[:, None])
            return
        C = torch.stack([D[lab == k].T @ D[lab == k] for k in range(K)]) / cnt[:, None, None]
        w, V = torch.linalg.eigh(C)
        if self.kind == "full":
            self.S = (V * self.clip(w)[:, None, :]) @ V.transpose(1, 2)
            return
        self.s = self.clip(w[:, :M - r].mean(1))
        gap = (w[:, M - r:] - self.s[:, None]).clamp_min(self.lo)
        self.W = V[:, :, M - r:] * gap.sqrt()[:, None, :]

    # ---- E-step ----
    def logp(self):
        """log pi_k N(observed part of column j) for all pairs."""
        X, O, mu = self.X, self.O, self.mu
        const = -.5 * log(2 * pi) * self.n[:, None]
        if self.kind == "diag":
            q = self.X2 @ (1 / self.s).T - 2 * (X @ (mu / self.s).T) + O @ (mu * mu / self.s + self.s.log()).T
            return const - .5 * q + self.lpi
        out = torch.zeros(self.N, len(mu), dtype=X.dtype, device=X.device)
        (self._logp_ppca if self.kind == "ppca" else self._logp_full)(out)
        return const + out + self.lpi

    def _logp_ppca(self, out):
        X, O, mu, r = self.X, self.O, self.mu, self.r
        e = self.X2.sum(1, keepdim=True) - 2 * (X @ mu.T) + O @ (mu * mu).T
        step = max(1, int(BLOCK / (self.N * r * r * 3)))
        I = torch.eye(r, dtype=X.dtype, device=X.device)
        for a in range(0, len(mu), step):
            W, m, s = self.W[a:a + step], mu[a:a + step], self.s[a:a + step]
            k = len(W)
            G = (O @ (W[..., None] * W[:, :, None, :]).transpose(0, 1).reshape(self.M, -1)).view(self.N, k, r, r)
            G += s[None, :, None, None] * I
            h = (X @ W.transpose(0, 1).reshape(self.M, -1)
                 - O @ (m[..., None] * W).transpose(0, 1).reshape(self.M, -1)).view(self.N, k, r, 1)
            L = torch.linalg.cholesky(G)
            y = torch.linalg.solve_triangular(L, h, upper=False)[..., 0]
            quad = (e[:, a:a + step] - y.square().sum(-1)) / s
            det = (self.n[:, None] - r) * s.log() + 2 * L.diagonal(dim1=-2, dim2=-1).log().sum(-1)
            out[:, a:a + step] = -.5 * (quad + det)

    def _logp_full(self, out):
        X, mu, M, K = self.X, self.mu, self.M, len(self.mu)
        S = self.S.reshape(K, M * M)
        for n, cols in self.groups:
            if n == 0:
                continue
            width = max(1, int(BLOCK / (3 * (n + 1) ** 2)))
            for J in cols.split(width):
                ii = self.idx[J, :n]
                flat = (ii[:, :, None] * M + ii[:, None, :]).reshape(-1)
                x, step = X[J[:, None], ii], max(1, width // len(J))
                for a in range(0, K, step):
                    k = min(K, a + step) - a
                    d = x - mu[a:a + k][:, ii]
                    A = X.new_empty(k, len(J), n + 1, n + 1)     # factor S and solve L y = d at once
                    A[..., :n, :n] = S[a:a + k].index_select(1, flat).view(k, len(J), n, n)
                    A[..., n, :n] = A[..., :n, n] = d
                    A[..., n, n] = BIG
                    L = torch.linalg.cholesky(A)
                    out[J, a:a + k] = (-.5 * L[..., n, :n].square().sum(-1)
                                       - L.diagonal(dim1=-2, dim2=-1)[..., :n].log().sum(-1)).T

    def estep(self):
        lp = self.logp()
        total = torch.logsumexp(lp, 1)
        return float(total.sum()), (lp - total[:, None]).exp()

    # ---- conditional moments for the pairs (column j, component k) with a relevant membership ----
    def pairs(self, R):
        k, j = torch.nonzero(R.T > DROP, as_tuple=True)
        return j, k, R[j, k]

    def latent(self, j, k):
        W = self.W[k] * self.O[j][..., None]
        A = W.transpose(1, 2) @ W + self.s[k][:, None, None] * torch.eye(self.r, dtype=W.dtype, device=W.device)
        L = torch.linalg.cholesky(A)
        h = W.transpose(1, 2) @ (self.X[j] - self.O[j] * self.mu[k])[..., None]
        return torch.cholesky_solve(h, L)[..., 0], self.s[k][:, None, None] * torch.cholesky_inverse(L)

    def conditional(self, j, k, cov):
        """Blocks of pairs: positions, missing rows, shift of their mean, and their covariance (full covariances)."""
        M, S = self.M, self.S.reshape(-1)
        for n, _ in self.groups:
            for p in torch.nonzero(self.count[j] == n)[:, 0].split(max(1, int(BLOCK / (6 * M * M)))):
                jj, kk = j[p], k[p]
                ii, hh = self.idx[jj, :n], self.idx[jj, n:]
                take = lambda u, v: S[(kk * M * M)[:, None, None] + u[:, :, None] * M + v[:, None, :]]
                C = take(hh, hh) if cov else None
                if n == 0 or n == M:
                    yield p, hh, self.X.new_zeros(hh.shape), C
                    continue
                d = self.X[jj[:, None], ii] - self.mu[kk[:, None], ii]
                L = torch.linalg.cholesky(take(ii, ii))
                T = torch.linalg.solve_triangular(L, torch.cat([take(ii, hh), d[..., None]], 2), upper=False)
                T, y = T[..., :-1], T[..., -1:]
                yield p, hh, (T.transpose(1, 2) @ y)[..., 0], C - T.transpose(1, 2) @ T if cov else None

    # ---- M-step ----
    def mstep(self, R):
        self.lpi = torch.log((R.sum(0) / self.N).clamp_min(1e-300))
        if self.kind != "diag":
            return (self._mstep_full if self.kind == "full" else self._mstep_ppca)(R, *self.pairs(R))
        c = R.T @ self.O
        ok, c1 = c > 1e-8, c.clamp_min(1e-8)
        mu = torch.where(ok, (R.T @ self.X) / c1, self.mu)
        s = (R.T @ self.X2 - 2 * mu * (R.T @ self.X) + mu * mu * (R.T @ self.O)) / c1
        self.mu, self.s = mu, self.clip(torch.where(ok, s, self.s))

    def _mstep_full(self, R, j, k, w):
        mass, M = R.sum(0), self.M
        s1, s2 = torch.zeros_like(self.mu), torch.zeros_like(self.S)
        flat = s2.view(-1)
        for p, hh, shift, C in self.conditional(j, k, True):
            jj, kk, ww = j[p], k[p], w[p]
            d = self.O[jj] * (self.X[jj] - self.mu[kk])
            d.scatter_(1, hh, shift)
            s1.index_add_(0, kk, ww[:, None] * d)
            s2.index_add_(0, kk, (ww[:, None] * d)[:, :, None] * d[:, None, :])
            at = (kk * M * M)[:, None, None] + hh[:, :, None] * M + hh[:, None, :]
            flat.index_add_(0, at.reshape(-1), (ww[:, None, None] * C).reshape(-1))
        ok, c = mass > 1e-8, mass.clamp_min(1e-8)
        d = s1 / c[:, None]
        S = s2 / c[:, None, None] - d[:, :, None] * d[:, None, :]
        S = torch.where(ok[:, None, None], (S + S.transpose(1, 2)) / 2, self.S)
        e, V = torch.linalg.eigh(S)
        self.mu = torch.where(ok[:, None], self.mu + d, self.mu)
        self.S = (V * self.clip(e)[:, None, :]) @ V.transpose(1, 2)

    def _mstep_ppca(self, R, j, k, w):
        K, M, q = len(self.mu), self.M, self.r + 1
        SS = torch.zeros(K, M, q * q, dtype=R.dtype, device=R.device)
        T = torch.zeros(K, M, q, dtype=R.dtype, device=R.device)
        size = torch.bincount(k, minlength=K)
        first = torch.cumsum(size, 0) - size
        order, sizes = torch.argsort(size, descending=True).tolist(), size.tolist()
        a = 0
        while a < K and sizes[order[a]]:                      # components of similar size are handled together
            big = sizes[order[a]]
            b = min(K, a + max(1, int(BLOCK / (big * (M * q + 2 * q * q + 3 * M)))))
            ks = torch.tensor([i for i in order[a:b] if sizes[i]], device=R.device)
            pos = first[ks][:, None] + torch.arange(big, device=R.device)
            inside = torch.arange(big, device=R.device) < size[ks][:, None]
            p = pos[inside]
            z, C = self.latent(j[p], k[p])
            z1 = torch.cat([z, torch.ones_like(z[:, :1])], 1)
            E = z1[:, :, None] * z1[:, None, :]
            E[:, :-1, :-1] += C
            Ez, zz = R.new_zeros(len(ks), big, q * q), R.new_zeros(len(ks), big, q)
            Ez[inside], zz[inside] = (w[p][:, None, None] * E).flatten(1), w[p][:, None] * z1
            o, x = R.new_zeros(len(ks), big, M), R.new_zeros(len(ks), big, M)
            o[inside], x[inside] = self.O[j[p]], self.X[j[p]]
            SS[ks] = o.transpose(1, 2) @ Ez
            T[ks] = x.transpose(1, 2) @ zz
            a = b
        SS = SS.view(K, M, q, q)
        old = torch.cat([self.W, self.mu[..., None]], 2)
        c = R.T @ self.O
        L, bad = torch.linalg.cholesky_ex(SS)
        ok = (bad == 0) & (c > 1e-8)
        L = torch.where(ok[..., None, None], L, torch.eye(q, dtype=R.dtype, device=R.device))
        new = torch.cholesky_solve(T[..., None], L)[..., 0]
        new = torch.where((ok & new.isfinite().all(-1))[..., None], new, old)
        res = R.T @ self.X2 - 2 * (new * T).sum(-1) + (new[..., None, :] @ SS @ new[..., None])[..., 0, 0]
        n = c.sum(1)
        self.W, self.mu = new[..., :-1], new[..., -1]
        self.s = self.clip(torch.where(n > 1e-8, res.sum(1) / n.clamp_min(1e-8), self.s))

    def complete(self, R):
        """Conditional mean of the missing entries."""
        if self.kind == "diag":
            return torch.where(self.O > 0, self.X, R @ self.mu)
        j, k, w = self.pairs(R)
        out = torch.zeros_like(self.X)
        if self.kind == "full":
            for p, hh, shift, _ in self.conditional(j, k, False):
                x = self.X.new_zeros(len(p), self.M)
                x.scatter_(1, hh, shift + self.mu[k[p][:, None], hh])
                out.index_add_(0, j[p], w[p][:, None] * x)
        else:
            step = max(1, int(BLOCK / (self.M * max(self.r, self.M) * 6)))
            for a in range(0, len(j), step):
                jj, kk = j[a:a + step], k[a:a + step]
                x = self.mu[kk] + (self.W[kk] @ self.latent(jj, kk)[0][..., None])[..., 0]
                out.index_add_(0, jj, w[a:a + step][:, None] * x)
        return torch.where(self.O > 0, self.X, out)


def fit(X, O, Z, lab, K, kind, r, lo, tol=1e-3, most=100):
    """EM until the log-likelihood per column gains less than tol. Returns the model, the memberships and a record."""
    g = Mixture(X, O, kind, r, lo)
    g.start(Z, lab, K)
    ll, R = g.estep()
    for it in range(1, most + 1):
        g.mstep(R)
        new, R = g.estep()
        gain, ll = (new - ll) / g.N, new
        if gain < tol:
            break
    nu = parameters(kind, K, g.M, r)
    return g, R, dict(kind=kind, r=r, k=K, loglik=ll, AIC=-2 * ll + 2 * nu, BIC=-2 * ll + nu * log(g.N), iterations=it)
