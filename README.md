# Locally Low-Rank Matrix Completion with Adaptive Cluster Counts

Code and per-trial results for the paper of this title by Ryohei Sasaki and Katsumi Konishi (manuscript in preparation
for submission). The method completes a matrix whose columns lie near a nonlinear manifold: columns are grouped into
clusters, every cluster is completed with a low-rank model, and the number of clusters is revised during the completion
by merging and splitting clusters according to a predicted completion error.

## Requirements

Python 3.12 and the packages in `requirements.txt` (NumPy, SciPy, PyTorch, and Pillow for the preparation of COIL-100).

    python -m venv venv
    . venv/bin/activate                  # Windows: venv\Scripts\activate
    pip install -r requirements.txt

A GPU is optional. The results of the paper were obtained with PyTorch 2.11.0 (CUDA 12.8) on an NVIDIA A100 80GB; the
times for different review intervals were measured on an NVIDIA L40S. If pip installs a build of PyTorch that does not
fit your GPU, see https://pytorch.org/get-started/locally/. Set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=4` and
`MKL_NUM_THREADS=4` to compare the computation times.

## Smallest example

    python demo.py

completes a synthetic 60 x 2000 matrix (condition 15, trial 1) in about half a minute on a CPU. Its output should contain

    number of clusters: 31 34 36 38 39 39 39 39
    relative squared error on the missing entries, proposed method:    0.036176

with the versions in `requirements.txt`. Other versions can give slightly different clusters; NumPy 1.20.1, SciPy 1.6.2 and
PyTorch 2.2.2, for example, gave 38 clusters and an error of 0.038473.

In your own code (`x` is a rows x columns array, `observed` a boolean array of the same shape; the values of `x` at the
unobserved entries are not used, but they must be finite):

```python
from lrmc.local import complete, initial
X = initial(x, observed, "cpu")
X, info = complete(X, x, observed, observed.mean(), seed=0)
```

Center and scale the rows as `lrmc.data.prepare` does for the real data if the means of the rows are far from zero.

## Files

| File | Content |
|---|---|
| `lrmc/partition.py` | predicted completion error, criterion, merging and splitting (Algorithm 1) |
| `lrmc/local.py` | initial completion, three partitions with boundary weights, alternating completion and revision (Algorithm 2), fixed numbers of clusters |
| `lrmc/data.py` | the 17 synthetic conditions, random seeds, observed entries, normalization |
| `lrmc/mixture.py` | Gaussian mixtures for incomplete columns, AIC and BIC |
| `lrmc/neighbors.py`, `lrmc/vmc.py`, `lrmc/llorma.py` | existing methods |
| `kfmc/run_kfmc.m` | settings of KFMC for the authors' MATLAB code |
| `run_trial.py` | one trial of any method, prints a JSON record |
| `make_tables.py` | tables of the paper from `results/` |
| `check_inputs.py` | checksums of the generated matrices and masks |
| `prepare_data.py` | real matrices from the original files |
| `results/*.csv` | results of all trials |

## Tables

`python make_tables.py` prints all tables from the results of the individual trials; a name prints one of them. One
trial is recomputed with `python run_trial.py CASE TRIAL METHOD`, where CASE is a condition (1-17) or `channel`,
`objects`, `pose`, `clothing`, and TRIAL is 1-20.

| Table | `make_tables.py` | Results | Methods of `run_trial.py` |
|---|---|---|---|
| Synthetic conditions | `conditions` | `main.csv` | `proposed`, `sweep` |
| Real data, validation | `real` | `main.csv` | `proposed`, `validation` |
| Existing methods (two tables) | `external` | `main.csv` | `nn`, `tsnn`, `matrixformer`, `vmc`, `llorma`, `mixture`; KFMC see below |
| One iteration after a revision | `one_step` | `one_step.csv` | `one-step` |
| Controls | `controls` | `main.csv` | `plain`, `unequal`, `squares` |
| Review interval, initial partition (two tables) | `interval` | `interval.csv`, `main.csv` | `interval --every 1 --start fine` etc. |
| AIC and BIC | `criteria` | `information_criteria.csv`, `main.csv` | `mixture` |

The figures of the paper are illustrations and are not produced here.

Columns of the results: `E` is the relative squared error on the missing entries, `k` the final number of clusters,
`k_start` the number after the initial partition, `k_reviews` the numbers after the reviews, and `seconds` the
computation time. In `main.csv` it covers the initial and the local completion, for `fixed_*` with all candidates (one
initial completion shared by the candidates, and for the real data a second one for the final run), and for an existing method
also the selection of its settings; `mixture_seconds` includes the initial completion and all fits. In `interval.csv` it is the
time of the local completion only, as in the paper. `run_trial.py` reports `seconds` in the same way, and in
`initial_seconds` the part spent on the initial completion. In `main.csv`, `fixed_*` is the fixed number of clusters with the smallest error on the missing entries for the synthetic
data (20 candidates, `sweep`), and the number chosen on held-out entries for the real data (`validation`). `plain_*`,
`unequal_*` and `squares_*` are the controls. `mixture_*` is the completion by the Gaussian mixture chosen by BIC. An empty
field means that VMC diverged (28 trials) or that the mixture was not timed on the same type of GPU. In `information_criteria.csv`,
`E` is the error of the local completion with the number of clusters chosen by the criterion, `floor` the lower bound
of the eigenvalues relative to the mean variance, `forms` the covariance forms compared, and `E_min`, `k_min` the best
fixed number of clusters.

## Data

The synthetic matrices are generated. The real data are not included. Get the original files, observe their terms, and run
`prepare_data.py`, which writes `data/*.npy` and compares them with the matrices used in the paper.

| Matrix | Source | Command |
|---|---|---|
| `channel` (128 x 13646) | DICHASUS cf0x, file dichasus-cf06, https://doi.org/10.18419/darus-2854 (CC BY 4.0) | `python prepare_data.py channel [FILE]` (without FILE, downloads 3.6 GB in pieces) |
| `objects` (256 x 2048) | COIL-100, https://www.cs.columbia.edu/CAVE/software/softlib/coil-100.php | `python prepare_data.py objects coil-100.zip` |
| `pose` (84 x 20000) | CMU Graphics Lab Motion Capture Database, http://mocap.cs.cmu.edu/ (`allasfamc.zip`) | `python prepare_data.py pose allasfamc.zip` |
| `clothing` (196 x 20000) | Fashion-MNIST, https://github.com/zalandoresearch/fashion-mnist (MIT) | `python prepare_data.py clothing train-images-idx3-ubyte.gz` |

## Existing methods

| Method | Here | Origin |
|---|---|---|
| NN, TS-NN | `lrmc/neighbors.py` | written from Sadhukhan, Paul and Dwivedi, AISTATS 2025 |
| LLORMA | `lrmc/llorma.py` | written from Lee et al., JMLR 17(15), 2016; weighted alternating least squares instead of gradient descent |
| Gaussian mixture | `lrmc/mixture.py` | own implementation of EM for incomplete data |
| VMC | `lrmc/vmc.py` | port of https://github.com/gregongie/vmc (MIT, see `THIRD_PARTY_NOTICES.txt`) |
| KFMC | settings only | https://github.com/jicongfan/Online-high-rank-matrix-completion, commit `f581bfc` |
| MatrixFormer | call only | https://github.com/jacobf18/MatrixFormer, v0.3.0; weights https://huggingface.co/Tabimpute/MatrixFormer |

**KFMC.** The paper used a PyTorch port of the authors' `KFMC.m`. It is not included because the original code has no license. The
authors' code can be run with the same settings in MATLAB:

    python run_trial.py 15 1 export --file kfmc.mat
    matlab -batch "cd kfmc; run_kfmc('../kfmc.mat', 'FOLDER_OF_KFMC.m')"
    python run_trial.py 15 1 score --file kfmc.mat

The random numbers differ from those of the port, and so does the error (0.1138 instead of 0.1113 in this trial).

**MatrixFormer.** Install the package from its repository (commit `f194710`, v0.3.0) and run
`python run_trial.py 15 1 matrixformer`; `--weights FOLDER` uses weights that were downloaded before. The SHA-256 of the
checkpoint used in the paper is `933850d7941afe58e5bdf838424ec7160cef9764fbcb26c6462c61c5648a3859`. The columns are given as
rows of the table in random order, with the default context limits and `amp_bfloat16`.

## Limits of the reproduction

- The masks are reproduced exactly on any machine. The last bits of the synthetic matrices depend on the processor and on
  the number of BLAS threads. With one thread on an AMD EPYC 7763 all checksums in `results/main.csv` are reproduced;
  elsewhere the entries differ by less than 1e-14.
- Repeated runs on a GPU are not always identical: sums over the columns of a cluster (`index_add_`) are not deterministic
  there by default, and a difference in the last bits can move a column to another cluster. Two runs of the same program on the same
  GPU gave 19 and 21 clusters and errors of 0.05277 and 0.05275 for `pose`, trial 1 (20 and 0.05270 in `main.csv`). With
  the option `--deterministic` of `run_trial.py`, repeated runs on the same GPU are identical; the results of the
  paper were computed without it.
- The size of the effect can be read from the 105 trials (five per matrix) that were run with the settings of the proposed method both
  on an A100 (`main.csv`) and on an L40S (`interval.csv`, start `one`, every 50): the errors differ by 0.21% in the median
  and by 9.5% at most (condition 14; 5.2% for `channel`), and the final numbers of clusters by 2 in the median and by 24
  at most. Condition 14 (no noise, errors near 0.001) varies most; one of our later runs of its trial 1 differed by 12%.
- TS-NN draws its pairs of columns on the device, so its thresholds differ between CPU and GPU.
- A full repetition needs a GPU: one trial takes from seconds (small matrices) to hours (AIC and BIC on large ones).

## License

MIT License (`LICENSE`). `lrmc/vmc.py` is a port of code by other authors; see `THIRD_PARTY_NOTICES.txt`. The real data, KFMC
and MatrixFormer are not included and have their own terms.
