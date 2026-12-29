"""Tables of the paper from the per-trial results in results/.   python make_tables.py [name ...]"""
import csv
from pathlib import Path
from statistics import median
import sys

import numpy as np
from scipy.stats import spearmanr

from lrmc.data import CONDITIONS, REAL

HERE = Path(__file__).resolve().parent / "results"
RIVALS = ("nn", "tsnn", "matrixformer", "vmc", "kfmc", "llorma", "mixture")
SETS = {"synthetic": [str(c) for c in CONDITIONS], "real": list(REAL)}


def read(name):
    with open(HERE / name, encoding="utf-8", newline="") as f:
        return [{k: number(v) if k not in ("condition", "k_reviews") else v for k, v in r.items()} for r in csv.DictReader(f)]


def number(v):
    try:
        return float(v)
    except ValueError:
        return v


def show(title, head, rows):
    rows = [[str(v) for v in r] for r in [head, *rows]]
    width = [max(len(r[i]) for r in rows) for i in range(len(head))]
    print(f"\n{title}")
    for r in rows:
        print("  ".join(v.rjust(w) for v, w in zip(r, width)))


def sig(v):
    return f"{v:.3g}"


def whole(v):
    return f"{round(v + 1e-9)}"


def compare(rows, name):
    """Trials in which the proposed method has the smaller error, and the median ratio of the errors."""
    rows = [r for r in rows if r[name + "_E"] != ""]
    return f"{sum(r['E'] < r[name + '_E'] for r in rows)}/{len(rows)}", f"{median(r['E'] / r[name + '_E'] for r in rows):.3f}"


main = read("main.csv")
of = lambda rows, c: [r for r in rows if r["condition"] == c]


def conditions():
    rows = []
    for c, (d, ell, s2, n, q) in CONDITIONS.items():
        t = of(main, str(c))
        ratio = [r["E"] / r["fixed_E"] for r in t]
        rows.append([c, d, ell, f"{float(s2):g}", n, q, sig(median(r["E"] for r in t)), sig(median(r["fixed_E"] for r in t)),
                     f"{median(ratio):.3f}", sum(v < 1 for v in ratio), sum(v <= 1.1 for v in ratio)])
    show("Synthetic data: proposed method and the smallest error among fixed numbers of clusters (tab:cases)",
         ["cond", "d", "ell", "s2", "N", "q", "proposed", "E_min", "ratio", "<E_min", "<=1.1E_min"], rows)


def real():
    from lrmc.data import REAL_COUNTS
    size = dict(channel=16, objects=11, pose=17, clothing=17)
    rows = []
    for c in REAL:
        t = of(main, c)
        m = lambda f: median(f(r) for r in t)
        rows.append([c, len(REAL_COUNTS[:size[c]]), sig(m(lambda r: r["E"])), sig(m(lambda r: r["fixed_E"])), compare(t, "fixed")[1],
                     compare(t, "fixed")[0], sig(m(lambda r: r["seconds"])), sig(m(lambda r: r["fixed_seconds"])),
                     f"{m(lambda r: r['fixed_seconds'] / r['seconds']):.2f}"])
    show("Real data: proposed method and the number of clusters chosen by validation (tab:real)",
         ["matrix", "candidates", "proposed", "validation", "ratio", "lower", "s", "s (validation)", "time ratio"], rows)


def external():
    rows = []
    for m in RIVALS:
        row = [m]
        for cases in SETS.values():
            t = [r for r in main if r["condition"] in cases]
            timed = [r for r in t if r[m + "_seconds"] != ""]
            row += [*compare(t, m), f"{median(r[m + '_seconds'] / r['seconds'] for r in timed):.2f}"]
        rows.append(row)
    row = ["best of 7"]
    for cases in SETS.values():
        t = [dict(E=r["E"], best_E=min(r[m + "_E"] for m in RIVALS)) for r in main if r["condition"] in cases and r["vmc_E"] != ""]
        row += [*compare(t, "best"), "-"]
    show("Existing methods (tab:external); synthetic, then real data", ["method"] + ["lower", "ratio", "time ratio"] * 2, rows + [row])
    rows = []
    for c in REAL:
        t = of(main, c)
        rows.append([c, sig(median(r["E"] for r in t))] + [sig(median(r[m + "_E"] for r in t)) for m in RIVALS]
                    + [f"{sum(r['E'] < min(r[m + '_E'] for m in RIVALS) for r in t)}/{len(t)}"])
    show("Median errors on the real data (tab:rivals)", ["matrix", "proposed", *RIVALS, "below all"], rows)


def one_step():
    steps = [r for r in read("one_step.csv") if r["changed"]]

    def line(name, t, rank):
        better = sum(r["E_change"] < r["E_keep"] for r in t)
        gain = [100 * (1 - r["E_change"] / r["E_keep"]) for r in t]
        rho = f"{spearmanr([1 - r['J_change'] / r['J_keep'] for r in t], gain)[0]:.3f}" if rank else "--"
        return [name, len(t), better, len(t) - better, f"{100 * better / len(t):.1f}", f"{median(gain):.3f}", rho]

    rows = [line(s, [r for r in steps if r["condition"] in cases], False) for s, cases in SETS.items()]
    rows += [line(f"after {t}", [r for r in steps if r["t"] == t], True) for t in range(50, 400, 50)]
    show("One iteration after a change of the main partition (tab:one)",
         ["", "changed", "change better", "keep better", "%", "gain %", "rank corr."], rows)


def controls():
    rows = []
    for name, cases in [("synthetic", SETS["synthetic"]), ("real", SETS["real"]), *[(c, [c]) for c in REAL]]:
        t = [r for r in main if r["condition"] in cases]
        rows.append([name] + [v for m in ("plain", "unequal", "squares") for v in compare(t, m)])
    show("Controls (tab:controls): no boundary weight; k, 1.5k and 2k clusters; within-cluster sum of squares",
         [""] + ["lower", "ratio"] * 3, rows)


def interval():
    D = {(r["start"], int(r["every"]), r["condition"], int(r["trial"])): r for r in read("interval.csv")}
    clock = {key: r["seconds"] for key, r in D.items()}
    for r in main:                                    # the proposed method itself: the runs of the main tables
        D["one", 50, r["condition"], int(r["trial"])] = r
    trials, steps = range(1, 21), (1, 5, 10, 20, 50, 100)
    ks = lambda s, e, c: median(D[s, e, c, i]["k"] for i in trials)
    ratio = lambda a, b, cases: median(D[(*a, c, i)]["E"] / D[(*b, c, i)]["E"] for c in cases for i in trials)
    syn, base = SETS["synthetic"], ("one", 1)
    rows = []
    for e in steps:
        row = [e, 399 // e]
        for s in ("one", "fine"):
            near = sum(abs(ks(s, e, c) / ks(*base, c) - 1) <= .2 for c in syn)
            seconds = median(clock[s, e, c, i] for c in syn for i in trials[:5])
            row += [f"{ratio((s, e), base, syn):.3f}", "-" if (s, e) == base else near, f"{seconds:.0f}"]
        rows.append(row)
    show("Review interval, synthetic data (tab:interval); start from one cluster, then from a fine partition",
         ["every", "reviews"] + ["ratio", "k close", "s"] * 2, rows)
    rows = []
    for c in syn + SETS["real"]:
        rows.append([c] + [whole(median(D[s, 1, c, i]["k_start"] for i in trials)) for s in ("one", "fine")]
                    + [whole(ks(s, e, c)) for s in ("one", "fine") for e in (1, 50)]
                    + [f"{ratio(a, b, [c]):.2f}" for a, b in ((("one", 50), base), (("fine", 1), base), (("fine", 50), ("one", 50)))])
    show("Initial partition (tab:intervalcases)", ["cond", "start one", "start fine", "one 1", "one 50", "fine 1", "fine 50",
                                                   "one50/one1", "fine1/one1", "fine50/one50"], rows)


def criteria():
    ic = read("information_criteria.csv")
    ours = {(r["condition"], r["trial"]): r for r in main}
    chosen = {rule: [r for r in ic if r["floor"] == 1e-3 and r["forms"] == "all" and r["rule"] == rule] for rule in ("AIC", "BIC")}
    within = lambda t: sum(r["E"] <= 1.1 * r["E_min"] for r in t)
    rows = []
    for cases in SETS.values():
        total = np.zeros(3, int)
        for c in cases:
            a, b = of(chosen["AIC"], c), of(chosen["BIC"], c)
            p = [dict(ours[c, r["trial"]], E_min=r["E_min"]) for r in a]
            m = lambda t, f: median(r[f] for r in t)
            count = [within(p), within(a), within(b)]
            total += count
            rows.append([c, whole(m(a, "k_min")), whole(m(p, "k")), whole(m(a, "k")), whole(m(b, "k")),
                         sig(m(a, "E_min")), sig(m(p, "E")), sig(m(a, "E")), sig(m(b, "E")), *count])
        rows.append(["total"] + [""] * 8 + total.tolist())
    show("Numbers of clusters chosen by AIC and BIC (tab:ic)",
         ["cond", "k(E_min)", "k", "k(AIC)", "k(BIC)", "E_min", "E", "E(AIC)", "E(BIC)", "<=1.1", "AIC", "BIC"], rows)


TABLES = dict(conditions=conditions, real=real, external=external, one_step=one_step, controls=controls, interval=interval,
              criteria=criteria)
if __name__ == "__main__":
    for name in sys.argv[1:] or TABLES:
        TABLES[name]()
