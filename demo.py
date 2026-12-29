"""Smallest example: complete one synthetic matrix (condition 15, 60 x 2000) with the proposed method."""
import torch

from lrmc import data
from lrmc.local import complete, initial

torch.set_grad_enabled(False)
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    torch.set_num_threads(1)             # the CPU part of the local completion runs in four threads itself
x, observed, _, q = data.load(15, trial=1)
X = initial(x, observed, device)
print(f"relative squared error on the missing entries, initial completion: {data.error(x, X.cpu().numpy(), ~observed):.6f}")
X, info = complete(X, x, observed, q, seed=data.kmeans_seed(15, 1, q))
print("number of clusters:", info["k_start"], *(h["k"] for h in info["history"]))
print(f"relative squared error on the missing entries, proposed method:    {data.error(x, X.cpu().numpy(), ~observed):.6f}")
print(f"local completion: {info['seconds']:.1f} s on {device}")
