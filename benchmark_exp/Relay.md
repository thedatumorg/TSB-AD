# Relay on TSB-AD-M

Relay scores each timestamp in a multivariate series offline. It fits a
three-fold, gap-separated ridge regression on the unlabeled input to predict
measurement channels from context channels. A frozen temporal decoder scores
both the raw measurements and the reliability-weighted residuals. The raw
score is retained where the residual view supplies weaker evidence.

The checkpoint at `TSB_AD/models/relay/Relay.pt` is from synthetic-only
pretraining (seed 41, validation-selected epoch 12). Its SHA-256 digest is
`5792dc0c540cfc80bd85c78453bff4a088915c23aee943372e51609d4dd83257`.

The bundled channel-role table is hand-curated from dataset descriptions,
feature headers, and unlabeled observations. The runner passes the dataset
family and feature header to match an exact schema. For an unmatched schema,
Relay treats every input channel as a measurement. Labels and anomaly
positions are not passed to the detector. Ridge fitting and calibration use
the complete unlabeled series, including observations later than the
timestamp being scored.

The dual-view ridge configuration was selected during prior development
experiments that included TSB-AD-M sources and inspected development scores.
The evaluation submitted here uses the full official TSB-AD-M evaluation
list and includes sources examined during development.

## Reproduce

Use the repository environment with PyTorch 2.3 or later. From the repository
root, with the official archive unpacked to `Datasets/TSB-AD-M/`:

```sh
mkdir -p relay_eval/metrics
python benchmark_exp/Run_Detector_M.py --AD_Name Relay \
    --dataset_dir Datasets/TSB-AD-M \
    --file_lsit Datasets/File_List/TSB-AD-M-Eva.csv \
    --score_dir relay_eval/scores --save_dir relay_eval/metrics --save True
```

The 180 evaluation series yield a mean VUS-PR of **0.510121**. The
per-series scores are in [Multi_Relay.csv](leaderboard_results/Multi_Relay.csv).
