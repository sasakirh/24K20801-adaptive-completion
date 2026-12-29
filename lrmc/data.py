"""The 17 synthetic conditions, the four real matrices, and the random draws of the paper."""
import hashlib
from pathlib import Path
import zlib

import numpy as np

ROWS, POOL_COLUMNS, FEATURES = 60, 100000, 1500
# condition: d, length scale, noise variance, columns, observation probability.
# Kept as strings, because the seeds below are checksums of texts that contain them.
CONDITIONS = {
    1: ("3", "0.2", "1e-2", 20000, .5), 2: ("2", "0.4", "1e-2", 20000, .5), 3: ("3", "0.4", "1e-2", 20000, .5),
    4: ("5", "0.7", "1e-2", 20000, .5), 5: ("4", "0.4", "1e-2", 20000, .5), 6: ("2", "0.1", "1e-2", 20000, .3),
    7: ("2", "0.1", "1e-2", 20000, .5), 8: ("3", "0.2", "1e-2", 5000, .5), 9: ("3", "0.2", "1e-2", 40000, .5),
    10: ("2", "0.4", "1e-1", 20000, .5), 11: ("3", "0.4", "1e-1", 20000, .3), 12: ("5", "0.7", "1e-1", 20000, .3),
    13: ("3", "0.4", "1e-2", 20000, .3), 14: ("3", "0.4", "0", 20000, .3), 15: ("3", "0.2", "1e-2", 2000, .5),
    16: ("3", "0.2", "1e-2", 80000, .5), 17: ("3", "0.2", "1e-1", 20000, .5)}
# Names used in the seed texts (they only define the random draws).
CODE = dict(zip(CONDITIONS, "syn1 m1 m2 m3 m4 m5 m6 n5k n40k h1 h2 h3 h4 h5 h6 h7 h8".split()))
CODE.update(channel="csi", objects="coil100", pose="cmuall_pos-n0", clothing="fashion-n0")
REAL = {"channel": 3, "objects": 6, "pose": 6, "clothing": 6}       # offset of the trial number in the k-means seeds
MATRIX_SHA256 = {
    "channel": "d73b166241158692d567fe8d4a61a19016fec68f84e7a6745561bb484977bcdf",
    "objects": "bee25a177ad564cc380b7686080fe6b7abc1a0853748c9a551abea92518fb7f5",
    "pose": "6164dc18a2e16352a0c16911d901a1f41da4596a01d238bd8fe57ac132303565",
    "clothing": "3848c8aadb1bb52976e01a69a2ba04ba65ea84bbf8a92f153447384f674d8721"}
SYNTHETIC_COUNTS = [6, 8, 12, 17, 24, 34, 48, 68, 97, 118, 145, 167, 194, 220, 250, 290, 334, 400, 500, 640]
REAL_COUNTS = [3, 4, 6, 8, 12, 17, 25, 35, 50, 70, 100, 140, 200, 280, 400, 560, 800]


def crc(text):
    return zlib.crc32(text.encode())


def sha256(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def synthetic(condition, trial):
    d, ell, s2, n, _ = CONDITIONS[condition]
    rng = np.random.default_rng(crc(f"H165 gp {d} {ell} {trial}"))
    points = rng.random((POOL_COLUMNS, int(d)))
    W = rng.standard_normal((FEATURES, int(d))) / float(ell)
    b = rng.uniform(0, 2 * np.pi, FEATURES)
    G = rng.standard_normal((ROWS, FEATURES)) * np.sqrt(2. / FEATURES)
    x = np.empty((ROWS, POOL_COLUMNS))
    for lo in range(0, POOL_COLUMNS, 4000):
        x[:, lo:lo + 4000] = G @ np.cos(points[lo:lo + 4000] @ W.T + b).T
    x = x / np.sqrt(x.var(axis=1).mean())
    if float(s2):
        x += np.sqrt(float(s2)) * np.random.default_rng(crc(f"H165 noise {d} {ell} {trial}")).standard_normal(x.shape)
    keep = np.random.default_rng(crc(f"H165 subset {trial}")).permutation(POOL_COLUMNS)[:n]
    return np.ascontiguousarray(x[:, np.sort(keep)])


def draw(case, trial, shape, kind, q):
    """kind: "mask" (observed entries) or "validation" (5% of them, held out). Joints of the poses are drawn as a whole."""
    rng = np.random.default_rng(crc(f"H165 {kind} {CODE[case]} {trial}"))
    if case == "pose":
        return np.repeat(rng.random((shape[0] // 3, shape[1])) < q, 3, axis=0)
    return rng.random(shape) < q


def load(case, trial, folder="data"):
    """Returns the matrix, the observed entries, the held-out entries and the nominal observation probability."""
    if case in CONDITIONS:
        x, q = synthetic(case, trial), CONDITIONS[case][4]
    else:
        x, q = np.load(Path(folder) / f"{case}.npy").astype(float), .5
        if sha256(x) != MATRIX_SHA256[case]:
            print(f"Warning: {case}.npy differs from the matrix used in the paper.")
    obs = draw(case, trial, x.shape, "mask", q)
    return x, obs, obs & draw(case, trial, x.shape, "validation", .05), q


def kmeans_seed(case, trial, q, k=1):
    """Seed of the clustering. q: value of rate()."""
    if case in CONDITIONS:
        d, ell, s2, n, _ = CONDITIONS[case]
        key = f"gp_d{d}_ell{float(ell):g}" + (f"_s2{float(s2):g}" if float(s2) else "") + f"_N{n}"
    else:
        key, trial = CODE[case].removesuffix("-n0"), trial + REAL[case]
    return crc(f"p87 km {key} {q:g} {k} t{trial}") % 2**31


def centre(x, obs):
    """Subtract the mean of the observed entries of every row."""
    return x - np.nanmean(np.where(obs, x, np.nan), axis=1, keepdims=True)


def scale(x, obs):
    return x / np.sqrt(np.square(x[obs]).mean())


def prepare(case, x, obs):
    """Input of the local methods: synthetic data as they are, real data centred and scaled by the observed entries."""
    return x if case in CONDITIONS else scale(centre(x, obs), obs)


def rate(case, obs, q):
    """Observation rate given to the criterion: nominal for synthetic data, realized for real data."""
    return q if case in CONDITIONS else float(obs.mean())


def counts(case, shape):
    """Candidate numbers of clusters. Real data: at least 18 columns per cluster on average."""
    return SYNTHETIC_COUNTS if case in CONDITIONS else [k for k in REAL_COUNTS if shape[1] / k >= 18]


def error(x, z, where):
    return float(np.square(z[where] - x[where]).sum() / np.square(x[where]).sum())
