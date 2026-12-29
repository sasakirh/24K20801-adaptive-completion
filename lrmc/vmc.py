"""Variety-based matrix completion (Ongie, Willett, Nowak and Balzano, ICML 2017): PyTorch port of the authors' MATLAB
code for the kernel of degree 2, https://github.com/gregongie/vmc, Copyright (c) 2017 Greg Ongie, MIT License
(full text in THIRD_PARTY_NOTICES.txt). Random numbers and rounding differ from the MATLAB version."""
import numpy as np
from scipy.linalg import svd
import torch

CHECKPOINTS = (100, 300, 1000)
RANK, OVERSAMPLING, EIG_TOL = 200, 10, 1e-7


def top_eigenpairs(multiply, n, rank, x, gen):
    """Randomized eigendecomposition of the kernel matrix (rsvdpsd.m)."""
    sketch = torch.randn(n, rank + OVERSAMPLING, device=x.device, dtype=x.dtype, generator=gen)
    for _ in range(3):
        sketch = multiply(sketch)
    Q = torch.linalg.qr(sketch).Q
    core = Q.T @ multiply(Q)
    try:
        U, ev, _ = torch.linalg.svd(core, full_matrices=False)
    except torch.linalg.LinAlgError as failure:
        if not torch.isfinite(core).all():
            raise ArithmeticError("projected kernel is not finite") from failure
        top = core.abs().max()
        U, ev, _ = svd((core / top).cpu().numpy(), full_matrices=False, lapack_driver="gesvd")
        U, ev = torch.as_tensor(U.copy(), device=x.device), torch.as_tensor(ev, device=x.device) * top
    return Q @ U[:, :rank], ev[:rank]


def iterate(y, observed, c, checkpoints=CHECKPOINTS):
    """Kernel (x'y + c)^2. Yields (iteration, completion) at the checkpoints."""
    top = y.square().sum(0).max().sqrt()
    samples = y / top
    x = samples.clone()
    gen = torch.Generator(device=y.device).manual_seed(126)
    d, n = x.shape
    rows, cols = torch.triu_indices(d, d, device=x.device)
    explicit = len(rows) + d + 1 < n / 3                 # use the quadratic features instead of the n x n kernel
    factor = torch.where(rows == cols, 1., 2.).to(x).sqrt()
    index = torch.zeros((d, d), dtype=torch.long, device=x.device)
    index[rows, cols] = index[cols, rows] = torch.arange(len(rows), device=x.device)
    rank, gamma = min(RANK, n - 10), 1.
    for it in range(1, max(checkpoints) + 1):
        if explicit:
            features = torch.empty((len(rows), n), device=x.device, dtype=x.dtype)
            for lo in range(0, n, 2048):
                block = x[:, lo:lo + 2048]
                features[:, lo:lo + 2048] = block[rows] * block[cols] * factor[:, None]

            def multiply(a):
                out = features.T @ (features @ a)
                return out + 2 * c * (x.T @ (x @ a)) + c * c * a.sum(0) if c else out
        else:
            gram = x.T @ x
            K = (gram + c).square_()

            def multiply(a):
                return K @ a
        V, ev = top_eigenpairs(multiply, n, rank, x, gen)
        B = V * ((gamma / (ev + gamma)).pow(.75) - 1)    # low-rank part of the weights; the identity part is added below
        step = torch.empty_like(x)
        if explicit:
            tensor = ((features @ B) / factor[:, None])[index].reshape(d, -1)
            for lo in range(0, n, 1024):
                part = x[:, None, lo:lo + 1024] * V[lo:lo + 1024].T[None]
                step[:, lo:lo + 1024] = tensor @ part.reshape(d * V.shape[1], -1)
            if c:
                step += c * ((x @ B) @ V.T)
        else:
            for lo in range(0, n, 1024):
                step[:, lo:lo + 1024] = x @ ((B @ V[lo:lo + 1024].T) * (gram[:, lo:lo + 1024] + c))
        step += x * (x.square().sum(0) + c)
        small = (ev < EIG_TOL * ev[0]).nonzero()
        if small.numel():
            rank = max(1, int(small[0]))
        new = torch.where(observed, samples, x - 2 * step)
        change = float(torch.linalg.vector_norm(new - x) / torch.linalg.vector_norm(x))
        x, gamma = new, max(1e-16, gamma / 1.01)
        if not np.isfinite(change):
            raise ArithmeticError(f"update is not finite at iteration {it}")
        if it in checkpoints or change < 1e-8:
            yield it, x * top
        if change < 1e-8:
            return


def complete(x, xv, obs, hold, error, device):
    """x, xv: normalized with all observed / with the training entries. The constant c and the number of iterations are
    chosen on the held-out entries; if the final run diverges, the next best setting is used."""
    put = lambda a, w: (torch.as_tensor(np.where(w, a, 0.), device=device, dtype=torch.float64),
                        torch.as_tensor(w, device=device))
    tried = []
    for c in (0, 1):
        try:
            for it, z in iterate(*put(xv, obs & ~hold), c):
                e = error(xv, z.cpu().numpy(), hold)
                if not np.isfinite(e):
                    raise ArithmeticError("validation error is not finite")
                tried.append((e, c, it))
        except (ArithmeticError, torch.linalg.LinAlgError) as failure:
            print(f"VMC, c={c}: {failure}")
    for _, c, it in sorted(tried, key=lambda t: t[0]):
        try:
            _, z = next(iterate(*put(x, obs), c, (it,)))
            return z.cpu().numpy(), dict(selected=[c, it])
        except (ArithmeticError, torch.linalg.LinAlgError) as failure:
            print(f"VMC, c={c}, {it} iterations: {failure}")
    raise ArithmeticError("no usable VMC setting")
