"""Integrity checks for the saved embeddings and a guard against stale derived results.

Why this exists: an interrupted Colab session can leave a file that is partly filled with zeros, and a progress
file that claims more rows than the data file really holds (the two files are copied to Drive at different moments).
Resuming blindly from such a pair produces a model that looks finished but has thousands of empty vectors.
"""
from __future__ import annotations

import hashlib
import os
import shutil

import numpy as np

from .config import Paths, model_specs
from .utils import log, read_json, write_json

DERIVED = ("spaces", "gt", "parts", "results", "figures")      # everything computed from the embeddings
FINGERPRINT = "emb_fingerprint.json"


def first_empty_row(path: str, chunk: int = 8192) -> int:
    """Index of the first row that is all zeros or holds a non-finite value (the number of rows if there is none)."""
    mm = np.load(path, mmap_mode="r")
    n = int(mm.shape[0])
    for s in range(0, n, chunk):
        x = np.asarray(mm[s:s + chunk])
        bad = ~np.isfinite(x).all(axis=1) | ~x.any(axis=1)
        if bad.any():
            return s + int(np.argmax(bad))
    return n


def resume_point(out_path: str, prog_path: str, n: int, margin: int = 256) -> int:
    """First row that must be (re)computed. Never trusts the progress file more than the data file itself."""
    if not os.path.exists(out_path):
        return 0
    try:
        mm = np.load(out_path, mmap_mode="r")
        if mm.ndim != 2 or int(mm.shape[0]) != n:
            return 0
        filled = first_empty_row(out_path)
    except Exception:
        return 0
    claimed = filled
    if os.path.exists(prog_path):
        try:
            claimed = int(read_json(prog_path)["done"])
        except Exception:
            claimed = filled                      # unreadable progress file: rely on the data alone
    done = min(claimed, filled)
    if done < claimed:
        log.warning(f"  progress file claimed {claimed} rows but only {filled} are filled; resuming from {max(0, done - margin)}")
    return n if done >= n else max(0, done - margin)


def emb_problem(paths: Paths, name: str) -> str | None:
    """None if the embeddings of one backbone are complete and healthy, otherwise a short reason."""
    meta = paths.emb_meta(name)
    if not os.path.exists(meta):
        return "no meta.json"
    try:
        m = read_json(meta)
    except Exception:
        return "meta.json is unreadable"
    for split in ("base", "query"):
        f = paths.emb(name, split)
        if not os.path.exists(f):
            return f"{split}.npy is missing"
        try:
            shape = np.load(f, mmap_mode="r").shape
        except Exception:
            return f"{split}.npy is unreadable"
        if shape[0] != int(m[f"n_{split}"]) or (m.get("dim") and shape[1] != int(m["dim"])):
            return f"{split}.npy has shape {tuple(shape)}, meta says {m[f'n_{split}']} x {m.get('dim')}"
        k = first_empty_row(f)
        if k < shape[0]:
            return f"{split}.npy has an empty or non-finite row at index {k} ({shape[0] - k} rows from there on may be missing)"
    return None


def fingerprint(cfg: dict, paths: Paths) -> str | None:
    """Short hash of the embeddings the derived results depend on (None while some backbone is not extracted)."""
    h = hashlib.sha1()
    for spec in model_specs(cfg):
        name = spec["name"]
        if not os.path.exists(paths.emb_meta(name)):
            return None
        h.update(name.encode())
        for split in ("base", "query"):
            f = paths.emb(name, split)
            if not os.path.exists(f):
                return None
            mm = np.load(f, mmap_mode="r")
            idx = np.unique(np.linspace(0, mm.shape[0] - 1, 257).astype(np.int64))
            h.update(str(mm.shape).encode())
            h.update(np.ascontiguousarray(mm[idx]).tobytes())
    return h.hexdigest()


def stale_guard(cfg: dict) -> None:
    """Delete derived results when the embeddings they were computed from have changed."""
    paths = Paths(cfg)
    fp = fingerprint(cfg, paths)
    if fp is None:
        return
    path = os.path.join(paths.out, FINGERPRINT)
    old = read_json(path).get("fingerprint") if os.path.exists(path) else None
    if old is not None and old != fp:
        log.warning("[guard] the embeddings changed since the earlier results were computed: "
                    "deleting spaces, ground truth, measurements and results so that they are computed again")
        for d in DERIVED:
            shutil.rmtree(os.path.join(paths.out, d), ignore_errors=True)
    if old != fp:
        write_json(path, {"fingerprint": fp})


def run_verify(cfg: dict) -> None:
    paths = Paths(cfg)
    bad = []
    for spec in model_specs(cfg):
        p = emb_problem(paths, spec["name"])
        log.info(f"[verify] {spec['name']:50s} {'OK' if p is None else 'PROBLEM: ' + p}")
        if p:
            bad.append(spec["name"])
    if bad:
        raise SystemExit(f"[verify] damaged embeddings: {bad}. Run the extract stage again (it repairs them), then verify again.")
    log.info("[verify] all embeddings are complete and healthy")
