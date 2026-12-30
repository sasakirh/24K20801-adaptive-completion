"""One trial of one method. Prints a JSON record.
Examples:  python run_trial.py 15 1 proposed
           python run_trial.py channel 3 validation --data data
           python run_trial.py 10 1 interval --start fine --every 1

`seconds` includes the initial completion, as in the paper, except for the method 'interval', where it is the time of the
local completion only. `initial_seconds` is the part spent on the initial completion."""
import argparse
import json
import os
import time

import numpy as np
import torch

from lrmc import data, llorma, mixture, neighbors, vmc
from lrmc.local import complete, complete_fixed, initial, kmeans, sync

CONTROLS = {"proposed": {}, "plain": dict(aux="plain"), "unequal": dict(aux="unequal"), "squares": dict(criterion="squares")}
RIVALS = ("nn", "tsnn", "vmc", "llorma", "matrixformer")
METHODS = [*CONTROLS, "interval", "one-step", "fixed", "sweep", "validation", "mixture", *RIVALS, "export", "score"]


class Trial:
    def __init__(self, a):
        self.a, self.case = a, int(a.case) if a.case.isdigit() else a.case
        self.raw, self.obs, self.hold, self.q = data.load(self.case, a.trial, a.data)
        self.device = a.device

    def start(self, observed):
        """Input and initial completion from the given observed entries, and the time they took."""
        begin = time.perf_counter()
        x = data.prepare(self.case, self.raw, observed)
        X = initial(x, observed, self.device)
        sync(X)
        return x, X, data.rate(self.case, observed, self.q), time.perf_counter() - begin

    def seed(self, q, k=1):
        return data.kmeans_seed(self.case, self.a.trial, q, k)

    def fixed(self, x, X, observed, q, k):
        Z, seconds = complete_fixed(X, observed, k, self.seed(q, k))
        return Z.cpu().numpy(), seconds

    def proposed(self, local_only=False, **options):
        x, X, q, first = self.start(self.obs)
        Z, info = complete(X, x, self.obs, q, self.seed(q), **options)
        if not local_only:
            info["seconds"] += first
        return dict(E=data.error(x, Z.cpu().numpy(), ~self.obs), initial_seconds=first, **info)

    def one_step(self):
        """At every review, one iteration with the old and with the revised partition from the same matrix."""
        x, X, q, _ = self.start(self.obs)
        rows = []

        def compare(t, state, old, new, cost):
            z = state.X.cpu().numpy()
            row = dict(t=t, k_keep=len(old), k_change=len(new), E_before=data.error(x, z, ~self.obs),
                       J_keep=cost.total(z, old), J_change=cost.total(z, new))
            for name, parts in (("keep", old), ("change", new)):
                branch = state.copy()
                branch.restart(parts)
                branch.advance(1)
                row["E_" + name] = data.error(x, branch.X.cpu().numpy(), ~self.obs)
            rows.append(row)

        complete(X, x, self.obs, q, self.seed(q), on_review=compare)
        return dict(reviews=rows)

    def sweep(self, x, X, observed, q, where, ks):
        """Error on the entries `where` for every fixed number of clusters."""
        out, total = {}, 0.
        for k in ks:
            z, seconds = self.fixed(x, X, observed, q, k)
            out[k], total = data.error(x, z, where), total + seconds
        return out, total

    def validation(self):
        """Choose the fixed number of clusters on held-out entries, then complete with all observed entries."""
        ks = data.counts(self.case, self.raw.shape)
        train = self.obs & ~self.hold
        x, X, q, first = self.start(train)
        errors, seconds = self.sweep(x, X, train, q, self.hold, ks)
        best = min(ks, key=lambda k: (errors[k], k))
        x, X, q, second = self.start(self.obs)
        z, last = self.fixed(x, X, self.obs, q, best)
        return dict(E=data.error(x, z, ~self.obs), k=best, seconds=first + seconds + second + last,
                    initial_seconds=first + second, validation=errors)

    def mixture(self):
        """AIC and BIC over all numbers of clusters and covariance forms: E of the local completion with the chosen
        number, and E_mixture of the conditional mean under the chosen mixture."""
        x, X, q, first = self.start(self.obs)
        put = lambda a: torch.as_tensor(a.T.copy(), dtype=torch.float64, device=self.device)
        Y, O, Z = put(np.where(self.obs, x, 0.)), put(self.obs), X.T.contiguous()
        n = self.obs.sum(1)
        v0 = np.square(np.where(self.obs, x - (np.where(self.obs, x, 0.).sum(1) / n)[:, None], 0.)).sum(1) / n
        records, best = [], {}
        begin = time.perf_counter()
        for k in data.counts(self.case, x.shape):
            lab = kmeans(X, k, self.seed(q, k) + k)
            for kind, r in mixture.FORMS:
                if kind == "full" and k > q * x.shape[1] / x.shape[0]:
                    continue
                model, R, rec = mixture.fit(Y, O, Z, lab, k, kind, r, self.a.floor * float(v0.mean()))
                records.append(rec)
                for rule in ("AIC", "BIC"):
                    if rule not in best or rec[rule] < best[rule][0][rule]:
                        z = model.complete(R).T.cpu().numpy()
                        best[rule] = rec, data.error(x, z, ~self.obs)
        out = dict(floor=self.a.floor, seconds=first + time.perf_counter() - begin, initial_seconds=first, fits=records)
        for rule, (rec, e) in best.items():
            z, _ = self.fixed(x, X, self.obs, q, rec["k"])
            out[rule] = dict(k=rec["k"], kind=rec["kind"], r=rec["r"], E=data.error(x, z, ~self.obs), E_mixture=e)
        return out

    def rival(self, method):
        """Existing methods. x, xv: normalized with all observed entries / with the training entries only."""
        real, train = self.case in data.REAL, self.obs & ~self.hold
        shift = lambda w: data.centre(self.raw, w) if real else self.raw
        x, xv = shift(self.obs), shift(train)
        if method in ("vmc", "llorma", "export"):
            x, xv = data.scale(x, self.obs), data.scale(xv, train)
        begin = time.perf_counter()
        if method in ("nn", "tsnn"):
            z, info = neighbors.complete(method, x, xv, self.obs, self.hold, self.device)
        elif method == "vmc":
            z, info = vmc.complete(x, xv, self.obs, self.hold, data.error, self.device)
        elif method == "llorma":
            grid = llorma.GRIDS[self.case if real else "synthetic"]
            t = self.a.trial + (data.REAL[self.case] if real else 0)
            seed = data.crc(f"p152 llorma {data.CODE[self.case].removesuffix('-n0')} {t}") % 2**31
            z, info = llorma.complete(x, xv, self.obs, self.hold, grid, seed, data.error, self.device)
        elif method == "matrixformer":
            z, info = matrixformer(x, self.obs, self.device, self.a.weights), {}
        elif method == "export":                                   # input of kfmc/run_kfmc.m
            from scipy.io import savemat
            savemat(self.a.file, dict(x=np.where(self.obs, x, 0.), xv=np.where(train, xv, 0.), held=np.where(self.hold, xv, 0.),
                                      observed=self.obs, train=train, hold=self.hold), do_compression=True)
            return dict(file=self.a.file)
        seconds = time.perf_counter() - begin
        return dict(E=data.error(x, z, ~self.obs), seconds=seconds, **info)

    def score(self):
        """Error of the completion written by kfmc/run_kfmc.m."""
        from scipy.io import loadmat
        x = data.scale(data.centre(self.raw, self.obs) if self.case in data.REAL else self.raw, self.obs)
        return dict(E=data.error(x, loadmat(self.a.file)["z"], ~self.obs))


def matrixformer(x, obs, device, weights):
    """Needs the package and the weights of MatrixFormer, which are not part of this repository (see README)."""
    from matrixformer import MatrixFormer
    order = np.random.default_rng(126).permutation(x.shape[1])
    model = MatrixFormer.from_pretrained(local_dir=weights, device=device, precision="amp_bfloat16")
    out = np.asarray(model.impute(np.where(obs, x, np.nan).T[order]))
    return out[np.argsort(order)].T


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("case", help="1-17, channel, objects, pose or clothing")
    p.add_argument("trial", type=int, help="1-20")
    p.add_argument("method", choices=METHODS)
    p.add_argument("--k", type=int, help="number of clusters for the method 'fixed'")
    p.add_argument("--every", type=int, default=50, help="iterations between reviews for the method 'interval'")
    p.add_argument("--start", choices=("one", "fine"), default="one", help="initial partition for the method 'interval'")
    p.add_argument("--floor", type=float, default=1e-3, help="bound on the eigenvalues for the method 'mixture'")
    p.add_argument("--file", default="kfmc.mat", help="file of the methods 'export' and 'score'")
    p.add_argument("--data", default="data", help="folder with the real matrices")
    p.add_argument("--weights", help="folder with the weights of MatrixFormer; downloaded by its package if not given")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--deterministic", action="store_true", help="identical results in repeated runs on the same GPU")
    a = p.parse_args()
    torch.set_grad_enabled(False)
    if a.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True, warn_only=True)
    if a.device != "cpu":                                # the CPU part of the local completion runs in four threads itself
        torch.set_num_threads(4 if a.method in RIVALS else 1)
    t = Trial(a)
    if a.method in CONTROLS:
        out = t.proposed(**CONTROLS[a.method])
    elif a.method == "interval":
        out = t.proposed(local_only=True, every=a.every, start=a.start)
    elif a.method == "one-step":
        out = t.one_step()
    elif a.method in ("fixed", "sweep"):
        ks = [a.k] if a.method == "fixed" else data.counts(t.case, t.raw.shape)
        x, X, q, first = t.start(t.obs)
        errors, seconds = t.sweep(x, X, t.obs, q, ~t.obs, ks)
        k = min(ks, key=lambda k: (errors[k], k))
        out = dict(E=errors[k], k=k, seconds=first + seconds, initial_seconds=first, errors=errors)
    elif a.method in ("validation", "mixture", "score"):
        out = getattr(t, a.method)()
    else:
        out = t.rival(a.method)
    print(json.dumps(dict(case=t.case, trial=a.trial, method=a.method, device=a.device, **out)))


if __name__ == "__main__":
    main()
