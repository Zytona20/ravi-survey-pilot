"""Experiment E: is the poor MAE result a property of masked image modelling or of the feature extraction?
(reviewers: "verify the MAE pipeline", "report results against a centered native space", "checkpoint, pooling or extraction?")

The MAE protocol for linear probing puts a BatchNorm without learned scale (a per-dimension standardization with the
statistics of the training set) between the class-token features and the classifier. This script applies the variants to the
SAVED class-token embeddings of the run and compares them, with no new forward pass:

  native        the class-token embedding, normalized (what the survey reported)
  centered      subtract the mean of the database, normalize again
  standardized  subtract the mean and divide by the standard deviation of every dimension, normalize again (the BatchNorm of
                the MAE protocol)
  whitened      PCA whitening to the native dimension, normalize again

For each variant it reports class precision@10 of exact search, mean cosine of random pairs, share of the largest eigenvalue,
and the skewness of the 10-occurrence. Fidelity after PCA to 256 / 128 / 64 dimensions is measured against the native
neighbours AND against the neighbours of the variant itself (a centered reference).

Usage:  python paper/mae_check.py -c runs/colab_survey/config.yaml [--model vit_base_patch16_224.mae]
Output: <out_dir>/results/mae_check.csv
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ravi.config import Paths, load_config  # noqa: E402
from ravi.data import load_native  # noqa: E402
from ravi.head import pca_fit  # noqa: E402
from ravi.knn import exact_knn  # noqa: E402
from ravi.metrics import label_precision_at_k, recall_at_k  # noqa: E402
from ravi.utils import l2n, log  # noqa: E402


def variants(xb_raw, xq_raw):
    mu, sd = xb_raw.mean(0), xb_raw.std(0) + 1e-8
    out = {"native": (l2n(xb_raw), l2n(xq_raw)),
           "centered": (l2n(xb_raw - mu), l2n(xq_raw - mu)),
           "standardized": (l2n((xb_raw - mu) / sd), l2n((xq_raw - mu) / sd))}
    W, m, ev = pca_fit(xb_raw[: min(len(xb_raw), 50000)], xb_raw.shape[1])
    ev = np.maximum(ev[: xb_raw.shape[1]], 1e-12)
    out["whitened"] = (l2n(((xb_raw - m) @ W.T) / np.sqrt(ev)), l2n(((xq_raw - m) @ W.T) / np.sqrt(ev)))
    return out


def hub_skew(db, k=10, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.choice(len(db), min(n, len(db)), replace=False)
    idx, _ = exact_knn(db, db[v], k + 1)
    idx = np.where(idx == v[:, None], -1, idx)
    occ = np.bincount(idx[idx >= 0].ravel(), minlength=len(db)).astype(float)
    s = occ.std()
    return float(((occ - occ.mean()) ** 3).mean() / s ** 3) if s > 0 else 0.0


def run(cfg, model):
    paths = Paths(cfg)
    xb, xq, yb, yq = load_native(paths, model, normalise=False)
    xb, xq = np.asarray(xb, dtype=np.float32), np.asarray(xq, dtype=np.float32)
    native_gt = None
    rows = []
    for name, (b, q) in variants(xb, xq).items():
        log.info(f"[mae_check] {model} {name}")
        gt, _ = exact_knn(b, q, 10)
        if name == "native":
            native_gt = gt
        rng = np.random.default_rng(0)
        a, c = rng.integers(0, len(b), 20000), rng.integers(0, len(b), 20000)
        cov_top = None
        s = b[rng.choice(len(b), min(20000, len(b)), replace=False)]
        ev = np.linalg.eigvalsh(np.cov(s.T.astype(np.float64)))[::-1]
        row = {"model": model, "variant": name, "dim": b.shape[1],
               "label_p10": label_precision_at_k(gt, yb, yq, 10) if yb is not None else np.nan,
               "mean_cos": float((b[a] * b[c]).sum(1).mean()), "top_eig_share": float(ev[0] / ev.sum()), "hub_skew": hub_skew(b),
               "agreement_with_native_top10": recall_at_k(gt, native_gt, 10)}
        for d in (256, 128, 64):
            if d >= b.shape[1]:
                continue
            W, m, _ = pca_fit(b[:50000], d)
            zb, zq = l2n((b - m) @ W.T), l2n((q - m) @ W.T)
            g2, _ = exact_knn(zb, zq, 10)
            row[f"fid_pca{d}_vs_own"] = recall_at_k(g2, gt, 10)
            row[f"fid_pca{d}_vs_native"] = recall_at_k(g2, native_gt, 10)
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(paths.out, "results", "mae_check.csv"), index=False)
    print(t.round(3).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--model", default="vit_base_patch16_224.mae")
    a = ap.parse_args(argv)
    run(load_config(a.config), a.model)


if __name__ == "__main__":
    main()
