"""Damaged embeddings must be detected and repaired, and stale derived results must never be reused."""
import json
import os

import numpy as np

from ravi.config import DEFAULTS, Paths
from ravi.integrity import emb_problem, fingerprint, first_empty_row, resume_point, stale_guard
from ravi.utils import write_json


def _npy(path, n=1000, d=8, filled=None):
    x = np.random.default_rng(0).standard_normal((n, d)).astype(np.float32)
    if filled is not None:
        x[filled:] = 0
    np.save(path, x)
    return x


def test_first_empty_row(tmp_path):
    p = str(tmp_path / "a.npy")
    _npy(p, 1000, 8, filled=600)
    assert first_empty_row(p) == 600
    _npy(p, 1000, 8)
    assert first_empty_row(p) == 1000
    x = np.load(p); x[300, 2] = np.nan; np.save(p, x)
    assert first_empty_row(p) == 300


def test_resume_never_trusts_a_progress_file_that_claims_too_much(tmp_path):
    p = str(tmp_path / "base.npy"); prog = p + ".progress.json"
    _npy(p, 1000, 8, filled=600)
    write_json(prog, {"done": 900})                       # the data copy is older than the progress copy
    assert resume_point(p, prog, 1000, margin=0) == 600
    write_json(prog, {"done": 400})                       # a progress file that claims less is respected
    assert resume_point(p, prog, 1000, margin=0) == 400
    open(prog, "w").write("")                             # empty file left by a cut-off session
    assert resume_point(p, prog, 1000, margin=0) == 600
    os.remove(prog)
    assert resume_point(p, prog, 1000, margin=0) == 600
    assert resume_point(str(tmp_path / "none.npy"), prog, 1000) == 0
    assert resume_point(p, prog, 999) == 0                # wrong shape: start again


def _setup(tmp_path, damaged):
    cfg = {**DEFAULTS, "out_dir": str(tmp_path), "models": [{"name": "m"}]}
    paths = Paths(cfg)
    _npy(paths.emb("m", "base"), 500, 8, filled=300 if damaged else None)
    _npy(paths.emb("m", "query"), 50, 8)
    write_json(paths.emb_meta("m"), {"model": "m", "dim": 8, "n_base": 500, "n_query": 50})
    return cfg, paths


def test_emb_problem_detects_a_half_filled_file(tmp_path):
    cfg, paths = _setup(tmp_path, damaged=True)
    assert "empty or non-finite row at index 300" in emb_problem(paths, "m")
    cfg, paths = _setup(tmp_path / "ok", damaged=False)
    assert emb_problem(paths, "m") is None
    os.remove(paths.emb("m", "query"))
    assert "missing" in emb_problem(paths, "m")


def test_stale_guard_deletes_derived_results_when_embeddings_change(tmp_path):
    cfg, paths = _setup(tmp_path, damaged=False)
    os.makedirs(tmp_path / "gt", exist_ok=True); (tmp_path / "gt" / "x.npz").write_bytes(b"1")
    os.makedirs(tmp_path / "results", exist_ok=True); (tmp_path / "results" / "r.csv").write_text("a")
    stale_guard(cfg)                                      # first call only records the fingerprint
    assert (tmp_path / "gt" / "x.npz").exists()
    stale_guard(cfg)                                      # nothing changed
    assert (tmp_path / "results" / "r.csv").exists()
    x = np.load(paths.emb("m", "base")); x[0] += 1.0; np.save(paths.emb("m", "base"), x)
    stale_guard(cfg)                                      # embeddings changed: derived results are removed
    assert not (tmp_path / "gt").exists() and not (tmp_path / "results" / "r.csv").exists()
    assert os.path.exists(paths.emb("m", "base"))         # the embeddings themselves are never touched
