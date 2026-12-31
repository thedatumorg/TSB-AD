### Scripts for running experiments / developing new methods in TSB-AD

* **Hyper-parameter Tuning**: `HP_Tuning_U.py` (univariate) / `HP_Tuning_M.py` (multivariate)

* **Benchmark Evaluation**: `Run_Detector_U.py` (univariate) / `Run_Detector_M.py` (multivariate)
    * Select the detector with `--AD_Name`, e.g. `python Run_Detector_U.py --AD_Name IForest`

* `benchmark_eval_results/`: Evaluation results of anomaly detectors across the time series in TSB-AD
    * All time series are normalized by z-score by default

---

## Develop your own algorithm

Your detector should subclass `BaseDetector` (`TSB_AD/models/base.py`) and expose:
* `fit(X)` and `decision_function(X)`, where `X` has shape `(n_samples, n_features)`
* a `decision_scores_` attribute (one anomaly score per timestamp; higher = more anomalous)

and be wrapped by a runner that returns a 1-D score array the same length as the input:
* `run_<Name>_Unsupervised(data, **HP)` — fits and scores the same series, **or**
* `run_<Name>_Semisupervised(data_train, data_test, **HP)` — fits on the (anomaly-free) train prefix, scores the test series

### The first way — submit a single self-contained script

Add one `Run_Custom_Detector.py`-style file in this folder (see `Run_Custom_Detector.py` for a template):
* **Step 1**: Implement the `Custom_AD` class
* **Step 2**: Implement the runner `run_Custom_AD_Unsupervised` or `run_Custom_AD_Semisupervised`
* **Step 3**: Specify the `Custom_AD_HP` hyper-parameter dict

### The second way — integrate into the repo (preferred for leaderboard inclusion)

* **Step 1**: Add `Custom_AD.py` under `TSB_AD/models/`
* **Step 2**: In `TSB_AD/model_wrapper.py`, add the runner `run_Custom_AD_Unsupervised` / `run_Custom_AD_Semisupervised`, **and** register the model name in `Unsupervise_AD_Pool` or `Semisupervise_AD_Pool` (the `Run_Detector_U/M.py` dispatcher raises if the name is in neither pool)
* **Step 3**: In `TSB_AD/HP_list.py`, add the hyper-parameters:
    * `Optimal_Uni_algo_HP_dict` / `Optimal_Multi_algo_HP_dict` — the single best config used by `Run_Detector_U/M.py` (required)
    * `Uni_algo_HP_dict` / `Multi_algo_HP_dict` — the search grid used by `HP_Tuning_U/M.py` (optional)
* **Step 4**: Apply a threshold to the anomaly score (if any)
* **Step 5**: Verify with `Run_Detector_U.py`/`Run_Detector_M.py` and submit your evaluation results [here](https://github.com/thedatumorg/TSB-AD/tree/main/benchmark_exp/leaderboard_results); once verified we will add it to the [🏆 Leaderboard](https://thedatumorg.github.io/TSB-AD/#leaderboard)

> 💡 Models are imported lazily inside `model_wrapper.py` (e.g. `from .models.Custom_AD import Custom_AD`), so a heavy or optional dependency only loads when its detector is actually selected.

🪧 **How to contribute your algorithm to TSB-AD**: open a pull request to the `main` branch following the steps above. We will test and evaluate the algorithm and include it in our [leaderboard](https://thedatumorg.github.io/TSB-AD/).

### Evaluate SRSA with six-scale Softplus on TSB-AD-M

SRSA returns a continuous offline anomaly score for every timestamp in a multivariate observation matrix. The frozen feature extractor is the 16,000-step SRSA-256 checkpoint pretrained on synthetic data. The full model has 29,509,059 parameters. Its encoder and anomaly head use 22,413,505 parameters, shared across all six resolutions.

1. For each channel, take the mean of consecutive, non-overlapping blocks of 1, 2, 4, 8, 16 and 32 observations. The last block uses its actual length. Each block is placed at the midpoint of its first and last observation.
2. Score each resolution in windows of 2,048 **view samples** with stride 512. A shorter view forms a single window. An end-aligned window covers any remaining tail. Compute the median and interquartile range (IQR) per channel **within each window**. Center by the median, divide by `max(0.001, IQR / 1.349)` when the IQR is at least 0.001 (otherwise divide by one), then clip to [−30, 30].
3. Average the frozen model's overlapping **logits** at each view sample. Linearly interpolate the resulting logits to the original integer time grid and extend the nearest endpoint value outside the sampled centers. Apply Softplus to each aligned logit, then take the arithmetic mean over the six scales. In NumPy the final operation is `np.logaddexp(0., aligned_logits).mean(axis=0)` for logits shaped `[6, time]`. Higher scores indicate stronger evidence of an anomaly.

All files use the same scales, window, stride and readout. The detector receives observations only through the unsupervised dispatcher. Window normalization and centered interpolation use observations on both sides of a timestamp, so this is retrospective scoring. Labels enter the benchmark evaluator after inference.

From the repository root with the multivariate CSVs under `Datasets/TSB-AD-M/`, run

```bash
pip install -e '.[srsa]'
mkdir -p eval/srsa-six-softplus/metrics
python benchmark_exp/Run_Detector_M.py --AD_Name SRSA --dataset_dir Datasets/TSB-AD-M --file_lsit Datasets/File_List/TSB-AD-M-Eva.csv --score_dir eval/srsa-six-softplus/scores --save_dir eval/srsa-six-softplus/metrics --save True
```

Use a fresh score directory for a full run. The upstream runner skips existing score files. The detector downloads the [pinned inference weights](https://huggingface.co/ayumurephael/SRSA-256-step16000/resolve/ae5837d89e66a0e1d1acc34e2209f7302ab606cf/srsa-256-step16000.pt) on first use and verifies SHA-256 `7349e86b9149233ec79e866035c85e32c636153a00181fe5634f934fb174f7aa`. To use a local copy, set `TSB_AD_SRSA_WEIGHTS` to its path. The reference evaluation used NVIDIA A100 GPUs with BF16 matrix products and FP32 residual states. CPU inference uses FP32.

The [180 per-file results](leaderboard_results/Multi_SRSA.csv) cover 19,588,816 scored timestamps. The file-macro mean VUS-PR is **0.47313211 (47.3132%)**.

### Evaluate BMPI-AD on TSB-AD-U

BMPI-AD is a non-neural, CPU-only semi-supervised detector with one frozen configuration (no hyper-parameters, `'BMPI_AD': {}`). It combines point, shape (MiniBatchKMeans), nearest-neighbour and silence channels, maps them to one scale with a BMPI-type joint normalisation, fuses them with scale-stability gates, and adds two operators that keep strong single-channel evidence: Adaptive Tail Protection and BMPI Signal Rescue. It uses the anomaly-free training prefix as reference and never sees labels. Dependencies: numpy, pandas, scipy, scikit-learn.

```bash
python benchmark_exp/Run_Detector_U.py --AD_Name BMPI_AD
```

The [350 per-file results](leaderboard_results/Uni_BMPI_AD.csv) on TSB-AD-U-Eva give a file-macro mean VUS-PR of **0.7150**. Method, protocol and an out-of-benchmark test on TAB: preprint [doi:10.5281/zenodo.25719536](https://doi.org/10.5281/zenodo.25719536); code: [github.com/ParfenovichDmitry/BMPI-AD](https://github.com/ParfenovichDmitry/BMPI-AD) (Apache-2.0).

### Evaluate BMPI-AD on TSB-AD-M

The same frozen BMPI-AD detector is applied to multivariate series by a fixed, label-free channel rule: every non-constant channel with more than two distinct values over the series is scored by the univariate BMPI-AD with the training prefix as reference, and the channel scores are merged at each step (mean with 1-3 continuous channels, mean of the 3 highest scores otherwise; mean over all non-constant channels when no channel is continuous). On univariate series the score is identical to the TSB-AD-U submission. No hyperparameters are tuned per dataset.

```bash
python benchmark_exp/Run_Detector_M.py --AD_Name BMPI_AD
```

The [180 per-file results](leaderboard_results/Multi_BMPI_AD.csv) on TSB-AD-M-Eva give a file-macro mean VUS-PR of **0.5740**.
