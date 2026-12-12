"""Run FC-JEPA (FastCode AI) on TSB-AD through the FC-JEPA API.

Same protocol as Run_Detector_U.py / Run_Detector_M.py: the train prefix is
read from the file name (``..._tr_<train_index>_...``), the full series is
scored, and the scores are evaluated here with ``get_metrics`` and
``find_length_rank(data[:, 0])``. Labels are never sent to the API.

    export FCJEPA_BASE_URL=... FCJEPA_API_KEY=...

One series:
    python Run_FCJEPA.py --filename 001_NAB_id_1_Facility_tr_1007_1st_2014.csv \
        --data_direc ../Datasets/TSB-AD-U/

A file list (resumes from --save, --shard k --n_shards n):
    python Run_FCJEPA.py --file_list ../Datasets/File_List/TSB-AD-U-Eva.csv \
        --data_direc ../Datasets/TSB-AD-U/ --save eval/FC-JEPA_U.csv
"""
from __future__ import annotations

import argparse
import io
import os
import time
import traceback
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

from TSB_AD.evaluation.metrics import get_metrics
from TSB_AD.utils.slidingWindows import find_length_rank


def fcjepa_scores(data, train_index, timeout=7200, retries=5):
    """Send a series (T, C) to the FC-JEPA API; returns one score in [0, 1] per step."""
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(data, dtype=np.float64), allow_pickle=False)
    req = urllib.request.Request(
        os.environ["FCJEPA_BASE_URL"].rstrip("/") + "/v1/score", data=buf.getvalue(), method="POST",
        headers={"Authorization": f"Bearer {os.environ['FCJEPA_API_KEY']}",
                 "Content-Type": "application/octet-stream",
                 "X-Train-Length": str(int(train_index))})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return np.load(io.BytesIO(r.read()), allow_pickle=False)
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == retries - 1:
                raise RuntimeError(f"FC-JEPA API error {e.code}: {e.read()[:300]!r}") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == retries - 1:
                raise
        time.sleep(2 ** attempt)


def score_file(filename, data_direc):
    df = pd.read_csv(os.path.join(data_direc, filename)).dropna()
    data = df.iloc[:, 0:-1].values.astype(float)
    label = df["Label"].astype(int).to_numpy()
    slidingWindow = find_length_rank(data[:, 0].reshape(-1, 1), rank=1)
    train_index = filename.split(".")[0].split("_")[-3]
    t0 = time.time()
    output = fcjepa_scores(data, train_index)
    run_time = time.time() - t0
    assert len(output) == len(label) and np.isfinite(output).all()
    res = get_metrics(output, label, slidingWindow=slidingWindow)
    return dict(file=filename, Time=round(run_time, 1), **res)


def main():
    ap = argparse.ArgumentParser(description="FC-JEPA on TSB-AD")
    ap.add_argument("--filename", default=None, help="one series (e.g. 001_NAB_id_1_..._tr_1007_1st_2014.csv)")
    ap.add_argument("--file_list", default=None, help="CSV whose first column lists series files")
    ap.add_argument("--data_direc", required=True)
    ap.add_argument("--save", default=None, help="per-series results CSV (file list mode; resumes)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    args = ap.parse_args()

    if args.filename:
        r = score_file(args.filename, args.data_direc)
        print(r)
        return

    files = pd.read_csv(args.file_list).iloc[:, 0].astype(str).str.strip().tolist()
    files = files[args.shard::args.n_shards]
    rows, done = [], set()
    if args.save and os.path.exists(args.save) and os.path.getsize(args.save) > 0:
        rows = [r for r in pd.read_csv(args.save).to_dict("records") if r.get("status") == "ok"]
        done = {r["file"] for r in rows}
    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
    for i, f in enumerate(files, 1):
        if f in done:
            continue
        try:
            r = dict(score_file(f, args.data_direc), status="ok")
            print(f"[{i}/{len(files)}] {f}  VUS-PR={r['VUS-PR']:.4f}  {r['Time']}s", flush=True)
        except Exception as e:
            traceback.print_exc()
            r = dict(file=f, status=f"error: {type(e).__name__}: {e}"[:300])
            print(f"[{i}/{len(files)}] {f}  ERROR", flush=True)
        rows.append(r)
        if args.save:
            pd.DataFrame(rows).to_csv(args.save, index=False)
    ok = pd.DataFrame([r for r in rows if r["status"] == "ok"])
    if len(ok):
        print(f"{len(ok)} series:", ok[["VUS-PR", "VUS-ROC", "AUC-PR", "AUC-ROC"]].mean().round(4).to_dict())


if __name__ == "__main__":
    main()
