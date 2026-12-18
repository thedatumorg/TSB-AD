"""Verified tensor-only checkpoint for MR-TRACE."""
import hashlib
import os
from pathlib import Path
import tempfile

import torch

NAME = "MR-TRACE-19k.pt"
SHA256 = "85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324"
URL = "https://huggingface.co/ayumurephael/MR-TRACE-19k/resolve/cff2bb61be856053e5ef4a25f643ea2dd8b5c0e8/" + NAME


def load_weights(path=None):
    """Check a user-provided or cached file, including on offline cache hits."""
    path = path or os.environ.get("MR_TRACE_WEIGHTS")
    if path is None:
        path = Path(torch.hub.get_dir()) / "checkpoints" / NAME
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                tmp_path = Path(tmp) / NAME
                torch.hub.download_url_to_file(URL, str(tmp_path), hash_prefix=SHA256)
                os.replace(tmp_path, path)
    with open(path, "rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024**2), b""):
            digest.update(chunk)
        if digest.hexdigest() != SHA256:
            raise ValueError(f"MR-TRACE checksum mismatch for {path}")
        f.seek(0)
        return torch.load(f, map_location="cpu", weights_only=True)
