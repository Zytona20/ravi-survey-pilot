"""Experiment C: database-size sweep (does the relation between geometry and graph search cost change with scale?).

For every encoder the native embeddings of a run are subsampled to each size N, an HNSW index is built, and we record
the distance evaluations per query that reach end-to-end recall@10 = 0.9 and 0.95, the median local intrinsic dimension of
the queries, the relative contrast of the queries, and the skewness of the 10-occurrence (hubness). The k-occurrence is
counted from a fixed number of sampled voters (default 20,000), so its value is comparable across sizes. Across encoders,
Spearman's rho between query LID and work is reported at each N.

Usage:  python paper/scale_sweep.py -c configs/colab_text_quora.yaml --sizes 50000 100000 250000 523000
        python paper/scale_sweep.py -c configs/colab_survey.yaml --sizes 10000 25000 50000 75750   (images)
Output: <out_dir>/results/scale_sweep.csv and scale_sweep_rho.csv
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ravi.config import Paths, load_config  # noqa: E402
from ravi.crossmodal import at_target, hnsw_sweep  # noqa: E402
from ravi.data import load_native  # noqa: E402
from ravi.geometry import lid_mle  # noqa: E402
from ravi.knn import exact_knn, sim_to_dist  # noqa: E402
from ravi.utils import log  # noqa: E402

EF = (10, 16, 32, 64, 128, 256, 512, 1024, 2048)


def hub_skew_voters(db, n_voters, k=10, seed=0):
    """Skewness of the k-occurrence when `n_voters` random database points vote for their k nearest neighbours."""
    rng = np.random.default_rng(seed)
    v = rng.choice(len(db), min(n_voters, len(db)), replace=False)
    idx, _ = exact_knn(db, db[v], k + 1)
    idx = np.where(idx == v[:, None], -1, idx)           # drop self votes
    occ = np.bincount(idx[idx >= 0].ravel(), minlength=len(db)).astype(np.float64)
    s = occ.std()
    return float(((occ - occ.mean()) ** 3).mean() / s ** 3) if s > 0 else 0.0


def one(db, xq, M, efc, k=10, seed=0):
    import faiss

    index = faiss.IndexHNSWFlat(db.shape[1], M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = efc
    index.add(np.ascontiguousarray(db, dtype=np.float32))
    gt, qs = exact_knn(db, xq, 20)
    sweep = hnsw_sweep(index, xq, gt[:, :k], k, EF)
    qd = sim_to_dist(qs)
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, len(xq), 20000), rng.integers(0, len(db), 20000)
    rand = sim_to_dist((xq[a] * db[b]).sum(1)).mean()
    out = {"qlid_median": float(np.nanmedian(lid_mle(qd, 20))), "rc_q10": float(rand / max(qd[:, 9].mean(), 1e-12))}
    for t in (0.9, 0.95):
        out[f"ndis@{t}"] = at_target(sweep, t)["ndis_at_target"]
    return out


def run(cfg, sizes, M=16, efc=200, n_voters=20000, seed=0):
    paths = Paths(cfg)
    rows = []
    for spec in cfg["models"]:
        name = spec["name"]
        xb, xq, _, _ = load_native(paths, name)
        xb, xq = np.asarray(xb, dtype=np.float32), np.asarray(xq, dtype=np.float32)
        perm = np.random.default_rng(seed).permutation(len(xb))
        for n in sizes:
            if n > len(xb):
                continue
            db = np.ascontiguousarray(xb[np.sort(perm[:n])])
            log.info(f"[scale] {name} N={n}")
            r = one(db, xq, M, efc)
            r.update(model=name, n_base=n, hub_skew=hub_skew_voters(db, n_voters))
            rows.append(r)
    t = pd.DataFrame(rows)
    res = os.path.join(paths.out, "results")
    os.makedirs(res, exist_ok=True)
    t.to_csv(os.path.join(res, "scale_sweep.csv"), index=False)
    from scipy.stats import spearmanr

    rho = []
    for n, g in t.groupby("n_base"):
        for t_ in (0.9, 0.95):
            ok = g[np.isfinite(g[f"ndis@{t_}"])]
            if len(ok) >= 4:
                r_, p_ = spearmanr(ok.qlid_median, ok[f"ndis@{t_}"])
                rho.append({"n_base": n, "target": t_, "n_encoders": len(ok), "spearman_qlid_vs_work": float(r_), "p": float(p_)})
    pd.DataFrame(rho).to_csv(os.path.join(res, "scale_sweep_rho.csv"), index=False)
    log.info(f"[scale] written to {res}")
    return t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--sizes", type=int, nargs="+", required=True)
    ap.add_argument("--voters", type=int, default=20000)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    run(cfg, a.sizes, n_voters=a.voters, seed=cfg["seed"])


if __name__ == "__main__":
    main()
