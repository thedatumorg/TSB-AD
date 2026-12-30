# ContextRiskKNN on TSB-AD-U

ContextRiskKNN produces one continuous anomaly score per timestamp. It uses the
benchmark's semi-supervised dispatch for the normal prefix. The detector is
offline. It can retrieve from the later, unlabeled observations in the same
record, so it is unsuitable for causal alerting.

## Scoring

1. Estimate a pointwise risk signal `p` using the four frozen
   [ICAD models](https://arxiv.org/abs/2612.20787). Reference draws use a
   fresh NumPy random state with seed 2024 for each file. A short prefix can
   cause the reference sampler to fall back to the full series.
2. For a reference window with start `a` and width `w`, assign the risk
   `min(1, p[a] + sum(max(0, p[t] - p[t-1]) for t in range(a+1, a+w)))`.
   This proxy counts the initial level and subsequent upward changes.
3. Use the statistics and shape distances from
   [DualRefKNN](../TSB_AD/models/DualRefKNN.py). Exclude reference windows
   that overlap the query. For each query let `C` be the root mean square
   of the remaining distances on the original grid. For a risk budget
   `u` between zero and one, take the smallest distance among eligible
   references with risk at most `u`, capped at `C`. Use `C` when no
   reference qualifies. Integrate this distance over the unit interval.
   Sorting the risks once per width and taking cumulative minima computes
   the exact step integral. Repeating a candidate in this list leaves the
   integral unchanged when the physical grid and cap stay fixed.
4. Aggregate overlapping queries and scales. Add the prefix reference
   curves and four times the point residual curve to the full-series
   retrieval score. Add its standardized value to the standardized ICAD
   signal. Higher scores are more anomalous.

For clarity, the distance and risk integrals in the implementation describe
the same quantity. For a fixed query, consider the rectangle of distance
thresholds from zero to `C` and risk thresholds from zero to one. At each
pair of thresholds, mark the point if no eligible reference meets both
bounds. At fixed risk, the marked width is the capped minimum distance.
At fixed distance, its height is the minimum risk with a default of one.
Integrating either cross-section gives the same marked area. This argument
also shows why the result is unchanged by repeated listings at a fixed cap.

The detector sees observations and the prefix length. It does not receive
labels, an event time, a file identifier or a source-specific configuration.
`fit` records only the prefix length. There is no gradient update. The fixed
configuration was selected using the 48 Tuning files. Earlier stages of the
research had access to Eva results. The run here reproduces a fixed method
on a public benchmark and should not be interpreted as a blind test.

## Running the benchmark

The reference run used Python 3.11.13, PyTorch 2.5.1+cu121, NumPy 1.26.4,
SciPy 1.13.1, pandas 2.2.3, scikit-learn 1.5.2 and statsmodels 0.14.4 on an
NVIDIA GeForce RTX 3060. For this run, Python hash seeding was set to zero.
MKL, OpenMP, OpenBLAS and NumExpr used one thread each. The four checkpoints
were available locally before timing. Use a CUDA device with BF16 support. Install a
compatible CUDA build of PyTorch and the repository dependencies including
statsmodels. From the root of this checkout, use the local package
(`python -m pip install -e .` in a fresh environment).

On first use the detector downloads four
[pinned checkpoints](https://huggingface.co/knoveleng/ICAD/tree/e9cfd055ac3deddb50c654a223cd9327a60c5d7b)
into the PyTorch cache. The loader verifies each SHA-256 before
`torch.load(..., weights_only=True)`. For offline operation, set
`ICAD_WEIGHTS` to a directory containing the four files below.
Copy `<member>/ckpt.pt` from that revision to `<member>.pt` in the directory.

| File | SHA-256 |
| --- | --- |
| `p9c.pt` | `91cb83afa001ff503c1bac9d3bc018c50f2c6dd59d65951af8a746714f6c0e2d` |
| `p9c_s1.pt` | `cd5153cd00ee8a142429bedba016b8ccad6ad96868467857094046b84666a289` |
| `p9c_s2.pt` | `ac5964effc4fca3c12947efdc7a761c3fbc11e7389cc1ad8b45e1a049ff78929` |
| `p12a.pt` | `eee7c2765adc741d0ee27f3f5d6263ae0685575ae242396e7c6f82b5b8aa6c57` |

The [inference implementation](../TSB_AD/models/ContextRiskKNN.py) includes
the MIT notice for the adapted [ICAD code](https://github.com/knoveleng/icad/tree/85deb060ecc154d2f28245da20b91805075d7504).
Only the frozen model instances and their reference lengths are cached across files.

Extract the univariate CSVs under `Datasets/TSB-AD-U`. Use a fresh score
directory for each run. The upstream script skips existing score files
and writes metrics for the files processed in the current invocation.
The option `--file_lsit` uses the spelling in the upstream script.

```bash
python -m unittest discover -s tests -p test_context_risk_knn.py
mkdir -p eval/context-risk/metrics
python benchmark_exp/Run_Detector_U.py --AD_Name ContextRiskKNN --dataset_dir Datasets/TSB-AD-U --file_lsit Datasets/File_List/TSB-AD-U-Eva.csv --score_dir eval/context-risk/scores --save_dir eval/context-risk/metrics --save True
```

## Checking the results

The [per-file results](leaderboard_results/Uni_ContextRiskKNN.csv) are the
unchanged metric CSV from a local run of the benchmark entry point on base
`4df77fb55fcf71c530e8a91a38840c72f322506d`, renamed for the leaderboard.
All 350 listed files were scored, covering 18,160,361 timestamps. Their
unweighted mean VUS-PR is **0.75632151**. The Eva files give 335 distinct
observation arrays with prefix length included in the key. One such input
also occurs in Tuning. All listed filenames retain their usual weight.
`Time` is the runner's detector time in
seconds, excluding benchmark evaluation. The runner computes the F scores
using its label-dependent evaluation procedure. They do not specify a
deployment threshold.

```python
import numpy as np
import pandas as pd

eva = pd.read_csv("Datasets/File_List/TSB-AD-U-Eva.csv")
res = pd.read_csv("eval/context-risk/metrics/ContextRiskKNN.csv")
assert res.file.tolist() == eva.file_name.tolist()
assert res.file.nunique() == len(res) == 350
assert np.isfinite(res.iloc[:, 1:].to_numpy()).all()
assert (res.Time > 0).all() and (res.iloc[:, 2:] != 0).any(axis=1).all()
print(res["VUS-PR"].mean())
```
