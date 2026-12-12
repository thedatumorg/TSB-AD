# FC-JEPA anomaly detector

**FastCode JEPA (FC-JEPA)**, by FastCode AI: a pretrained time-series model for
anomaly detection, served through the FC-JEPA API.

Setting: semi-supervised. The train prefix `data[:train_index]` is used without
labels, and the full series is scored. One configuration is used for every series.

## Results

TSB-AD Eva sets (350 univariate, 180 multivariate series, no failures):

| Benchmark | VUS-PR | VUS-ROC | AUC-PR | AUC-ROC | Standard-F1 | PA-F1 | Event-based-F1 | R-based-F1 | Affiliation-F |
|---|---|---|---|---|---|---|---|---|---|
| TSB-AD-U | 0.651 | 0.926 | 0.617 | 0.910 | 0.640 | 0.776 | 0.721 | 0.646 | 0.921 |
| TSB-AD-M | 0.566 | 0.889 | 0.529 | 0.870 | 0.577 | 0.772 | 0.675 | 0.580 | 0.893 |

Per-series VUS-PR (leaderboard format):
`leaderboard_results/{Uni,Multi}_FC-JEPA.csv`. All nine metrics per series:
`leaderboard_results/FC-JEPA_{uni,multi}_allMetrics.csv`.

## Parameters

| Part | Parameters |
|---|---|
| Pretrained model (frozen) | 6,376,576 |
| Fit per series on the train prefix, without labels | 494,208 |
| **Total used to score a series** | **6,870,784** |

## Run

From `benchmark_exp/`, with TSB-AD installed. No GPU is needed.

```bash
export FCJEPA_BASE_URL=...   # the FC-JEPA API endpoint
export FCJEPA_API_KEY=...    # provided on request
# one series
python Run_FCJEPA.py --filename 001_NAB_id_1_Facility_tr_1007_1st_2014.csv \
    --data_direc ../Datasets/TSB-AD-U/
# a whole list (resumes from --save; shard with --shard k --n_shards n)
python Run_FCJEPA.py --file_list ../Datasets/File_List/TSB-AD-U-Eva.csv \
    --data_direc ../Datasets/TSB-AD-U/ --save eval/FC-JEPA_U.csv
python Run_FCJEPA.py --file_list ../Datasets/File_List/TSB-AD-M-Eva.csv \
    --data_direc ../Datasets/TSB-AD-M/ --save eval/FC-JEPA_M.csv
```

## API

| Endpoint | Request | Reply |
|---|---|---|
| `POST /v1/score` | headers `Authorization: Bearer <key>`, `X-Train-Length: <train_index>`; body: `.npy` float64 array (T, C) | `.npy` float64 array (T,), scores in [0, 1] |
| `GET /v1/health` | none | `{"status": "ok"}` |

The series values and the train length are sent to the API. Labels and file
names are not: the metrics are computed locally with `get_metrics`, following
`Run_Detector_U.py` / `Run_Detector_M.py`.
