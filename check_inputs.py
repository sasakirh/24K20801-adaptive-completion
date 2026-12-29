"""Compare the generated matrices and masks with the checksums of the inputs used in the paper (results/main.csv).
python check_inputs.py [condition ...]     conditions 1-17 by default; real matrices are read from data/.
The matrix checksums hold bit for bit only on processors for which OpenBLAS uses the same kernels as on ours (AMD EPYC
7763, Linux). Elsewhere the entries differ by rounding (below 1e-14) and only the masks have identical checksums."""
import csv
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"        # the last bits of the matrices depend on the number of threads

from lrmc import data

rows = list(csv.DictReader(open(Path(__file__).resolve().parent / "results" / "main.csv", encoding="utf-8")))
for case in sys.argv[1:] or map(str, data.CONDITIONS):
    good = [0, 0, 0]
    for r in rows:
        if r["condition"] == case:
            x, obs, _, _ = data.load(int(case) if case.isdigit() else case, int(r["trial"]))
            for i, same in enumerate((data.sha256(x) == r["matrix_sha256"], data.sha256(obs) == r["mask_sha256"], True)):
                good[i] += same
    print(f"{case}: matrices {good[0]}/{good[2]}, masks {good[1]}/{good[2]}", flush=True)
