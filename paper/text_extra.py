"""Experiment B, step 3 (after `python -m ravi reduce gt geometry bench collect survey`):
the measurements that need relevance judgments or a held-out document query set.

  P2 on text   natural queries against the index versus held-out DOCUMENTS used as queries (in-distribution),
               both on the same native HNSW index: search work at recall 0.9 and 0.95, shift ratio, query LID.
  quality      nDCG@10 against the BEIR relevance judgments, for exact search in the native and PCA spaces and for HNSW
               at each efSearch (distance evaluations per query), which gives quality at a search budget for text.

Usage:  python paper/text_extra.py -c configs/colab_text_fiqa.yaml [--symmetric]
Outputs: <out_dir>/results/text_p2.csv, text_budget.csv
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ravi.config import Paths, load_config, make_space_id  # noqa: E402
from ravi.crossmodal import at_target, hnsw_sweep, query_geometry  # noqa: E402
from ravi.data import load_native  # noqa: E402
from ravi.knn import exact_knn, sim_to_dist  # noqa: E402
from ravi.utils import l2n, log, read_json  # noqa: E402


def ndcg_at_k(found: np.ndarray, qids, cids, qrels, k=10, exclude_self=False) -> float:
    """nDCG@k with graded relevance. With exclude_self a document with the id of the query is skipped (Quora)."""
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    vals = []
    for i, q in enumerate(qids):
        rel = qrels[q]
        ranked = [cids[j] for j in found[i] if j >= 0]
        if exclude_self:
            ranked = [c for c in ranked if c != q]
        gains = np.array([rel.get(c, 0.0) for c in ranked[:k]])
        dcg = float((gains * disc[: len(gains)]).sum())
        ideal = np.sort(np.array(list(rel.values())))[::-1][:k]
        idcg = float((ideal * disc[: len(ideal)]).sum())
        if idcg > 0:
            vals.append(dcg / idcg)
    return float(np.mean(vals)) if vals else float("nan")


def _hnsw(x, M, efc, seed=0):
    import faiss

    idx = faiss.IndexHNSWFlat(x.shape[1], M, faiss.METRIC_INNER_PRODUCT)
    idx.hnsw.efConstruction = efc
    idx.add(np.ascontiguousarray(x, dtype=np.float32))
    return idx


def p2_text(xb, xq, n_held=2000, M=16, efc=200, ef=(10, 16, 32, 64, 128, 256, 512, 1024, 2048), seed=0):
    rng = np.random.default_rng(seed)
    held = np.sort(rng.choice(len(xb), min(n_held, len(xb) // 10), replace=False))
    mask = np.ones(len(xb), bool)
    mask[held] = False
    db, xd = xb[mask], xb[held]
    index = _hnsw(db, M, efc)
    s = rng.choice(len(db), min(20000, len(db)), replace=False)
    sample = db[s]
    _, nn = exact_knn(sample, sample, 1, exclude_self=True)
    nn1 = float(sim_to_dist(nn[:, 0]).mean())
    rows = []
    for name, q in (("natural queries", xq), ("held-out documents", xd)):
        gt, _ = exact_knn(db, q, 10)
        sweep = hnsw_sweep(index, q, gt, 10, ef)
        geo = query_geometry(sample, nn1, q)
        row = {"query_type": name, "n_queries": len(q), **geo}
        for t in (0.9, 0.95):
            r = at_target(sweep, t)
            row[f"ndis@{t}"] = r["ndis_at_target"]
        rows.append(row)
    return pd.DataFrame(rows)


def run(cfg, qrels, cids, qids, exclude_self=False):
    paths = Paths(cfg)
    res = os.path.join(paths.out, "results")
    os.makedirs(res, exist_ok=True)
    p2_rows, bud_rows = [], []
    for spec in cfg["models"]:
        name = spec["name"]
        xb, xq, _, _ = load_native(paths, name)
        xb, xq = np.asarray(xb, dtype=np.float32), np.asarray(xq, dtype=np.float32)
        log.info(f"[text_extra] {name}: P2")
        d = p2_text(xb, xq)
        d.insert(0, "model", name)
        p2_rows.append(d)
        log.info(f"[text_extra] {name}: quality at a budget")
        for red, dim in [("native", xb.shape[1])] + [("pca", int(x)) for x in (256, 128, 64) if x < xb.shape[1]]:
            if red == "native":
                zb, zq = xb, xq
            else:
                sd = paths.space_dir(make_space_id(name, red, dim))
                zb, zq = np.load(os.path.join(sd, "base.npy")), np.load(os.path.join(sd, "query.npy"))
            gt, _ = exact_knn(zb, zq, 10)
            bud_rows.append({"model": name, "space": f"{red}{dim}", "dim": dim, "efSearch": 0, "ndis": float(len(zb)),
                             "ndcg10": ndcg_at_k(gt, qids, cids, qrels, 10, exclude_self), "kind": "exact"})
            index = _hnsw(zb, 16, 200)
            sweep = hnsw_sweep(index, zq, gt, 10, (10, 16, 32, 64, 128, 256, 512, 1024))
            for r in sweep:
                index.hnsw.efSearch = r["efSearch"]
                _, found = index.search(np.ascontiguousarray(zq, dtype=np.float32), 10)
                bud_rows.append({"model": name, "space": f"{red}{dim}", "dim": dim, "efSearch": r["efSearch"], "ndis": r["ndis"],
                                 "ndcg10": ndcg_at_k(found, qids, cids, qrels, 10, exclude_self), "kind": "hnsw"})
    pd.concat(p2_rows).to_csv(os.path.join(res, "text_p2.csv"), index=False)
    pd.DataFrame(bud_rows).to_csv(os.path.join(res, "text_budget.csv"), index=False)
    log.info(f"[text_extra] written to {res}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--symmetric", action="store_true", help="Quora: a document with the id of the query is not a valid answer")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    paths = Paths(cfg)
    tdir = os.path.join(paths.out, "text")
    ids = read_json(os.path.join(tdir, "ids.json"))
    run(cfg, read_json(os.path.join(tdir, "qrels.json")), ids["corpus_ids"], ids["query_ids"], a.symmetric)


if __name__ == "__main__":
    main()
