#!/usr/bin/env bash
# One-shot RAFA_ZS experiment on TSB-AD-U — runs from zero on a fresh machine:
#   1. creates .venv, installs torch + deps + chromadb
#   2. downloads + extracts the TSB-AD-U dataset
#   3. runs the full RAFA_ZS benchmark (350 series)
#   4. prints the mean VUS-PR summary
# Usage: bash run_rafa.sh
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3}

# ---------------------------------------------------------------- 1. env ----
if [ ! -x .venv/bin/python ]; then
    echo ">> Creating virtualenv .venv"
    "$PY" -m venv .venv
    ./.venv/bin/pip install --upgrade pip
    echo ">> Installing torch (CUDA wheels; use CPU index if no NVIDIA GPU)"
    ./.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128 \
        || ./.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
    echo ">> Installing requirements"
    ./.venv/bin/pip install -r requirements.txt
    echo ">> Installing chromadb (RAFA dependency, not in requirements.txt)"
    ./.venv/bin/pip install chromadb
else
    echo ">> .venv already exists; skipping setup (delete .venv to force reinstall)"
fi

# ------------------------------------------------------------- 2. dataset ---
if [ ! -f Datasets/File_List/TSB-AD-U-Eva.csv ]; then
    echo ">> Downloading TSB-AD-U dataset"
    mkdir -p Datasets
    curl -L --fail -o Datasets/TSB-AD-U.zip https://www.thedatum.org/datasets/TSB-AD-U.zip
    echo ">> Extracting"
    cd Datasets && unzip -q TSB-AD-U.zip && cd ..
fi

# --------------------------------------------------------------- 3. run -----
echo ">> Running RAFA_ZS benchmark (350 series; expect ~30-60 min on CPU)"
cd benchmark_exp
PYTHONPATH=.. ../.venv/bin/python Run_Detector_U.py \
    --AD_Name RAFA_ZS --save True 2>&1 | tee 000_run_RAFA_ZS.log
cd ..

# ------------------------------------------------------------- 4. summary ---
./.venv/bin/python - <<'EOF'
import pandas as pd
df = pd.read_csv('benchmark_exp/eval/metrics/uni/RAFA_ZS.csv')
print(f"\n=== RAFA_ZS | TSB-AD-U | {df.shape[0]} series ===")
for c in ['VUS-PR', 'AUC-PR', 'Standard-F1', 'PA-F1', 'Event-based-F1']:
    if c in df.columns:
        print(f"  {c:16s} mean = {df[c].mean():.4f}")
EOF
