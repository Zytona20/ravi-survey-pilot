"""Experiment D: measure the navigation and discrimination channels separately (reviewers: "no estimator for each channel",
"the pilot measures aggregate work only", "P2 does not validate the navigation mechanism").

Replays Faiss HNSW searches and splits the distance evaluations of every query by the first-hit rule (ravi/channels.py):
W_nav before the first true neighbour is evaluated, W_disc afterwards.

Modes
  spaces      every space of a run (native, PCA, heads) at the efSearch that reaches index recall@10 = target.
              Output channel_split.csv, channel_split_rho.csv (Spearman of each channel with query LID, hubness and shift)
  crossmodal  P2 on images: image queries versus CLIP text queries on one index (needs the `crossmodal` stage of the run).
              Output channel_split_p2.csv
  text        P2 on text: natural queries versus held-out documents used as queries, per model (needs paper/extract_text.py).
              Output channel_split_text.csv

Usage:  python paper/channel_split.py -c runs/colab_survey/config.yaml --mode spaces
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ravi.channels import decompose  # noqa: E402
from ravi.config import Paths, list_spaces, load_config  # noqa: E402
from ravi.crossmodal import at_target, hnsw_sweep  # noqa: E402
from ravi.data import load_native, load_space  # noqa: E402
from ravi.knn import exact_knn  # noqa: E402
from ravi.utils import log  # noqa: E402

EF = (10, 16, 32, 64, 128, 256, 512, 1024, 2048)


def _index(db, M=16, efc=200):
    import faiss

    idx = faiss.IndexHNSWFlat(db.shape[1], M, faiss.METRIC_INNER_PRODUCT)
    idx.hnsw.efConstruction = efc
    idx.add(np.ascontiguousarray(db, dtype=np.float32))
    return idx


def ef_for_target(index, db, xq, target, k=10):
    gt, _ = exact_knn(db, xq, k)
    sweep = hnsw_sweep(index, xq, gt, k, EF)
    t = at_target(sweep, target)
    return int(t["ef_at_target"]) if t["reaches_target"] else None


def decompose_at_target(db, xq, target=0.9, n_queries=1000, seed=0):
    db = np.ascontiguousarray(db, dtype=np.float32)
    xq = np.ascontiguousarray(xq, dtype=np.float32)
    index = _index(db)
    ef = ef_for_target(index, db, xq, target)
    if ef is None:
        return None
    r = decompose(db, xq, ef, index=index, n_queries=n_queries, seed=seed)
    r.pop("per_query_W"), r.pop("per_query_nav")
    r["target"] = target
    return r


def mode_spaces(cfg, target, n_queries):
    paths = Paths(cfg)
    rows = []
    for s in list_spaces(cfg, paths):
        xb, xq, _, _ = load_space(paths, s)
        log.info(f"[channels] {s['space_id']}")
        r = decompose_at_target(np.asarray(xb), np.asarray(xq), target, n_queries)
        if r is None:
            log.info("  target not reached, skipped")
            continue
        rows.append({"space_id": s["space_id"], "model": s["model"], "reduction": s["reduction"], "dim": s["dim"], **r})
    t = pd.DataFrame(rows)
    res = os.path.join(paths.out, "results")
    t.to_csv(os.path.join(res, "channel_split.csv"), index=False)
    geo_path = os.path.join(res, "geometry.csv")
    if os.path.exists(geo_path):
        from scipy.stats import spearmanr

        geo = pd.read_csv(geo_path)
        m = t.merge(geo[["space_id"] + [c for c in ("qlid_median", "hub_skew", "rc_q10", "qshift_nn") if c in geo]], on="space_id", how="left")
        out = []
        for scope, g in (("all spaces", m), ("256 dimensions", m[m.dim == 256])):
            for ch in ("W", "W_nav", "W_disc"):
                for pred in ("qlid_median", "hub_skew", "rc_q10"):
                    if pred in g and g[pred].notna().sum() >= 4:
                        r_, p_ = spearmanr(g[pred], g[ch])
                        out.append({"scope": scope, "channel": ch, "predictor": pred, "n_spaces": int(g[pred].notna().sum()),
                                    "spearman": float(r_), "p": float(p_)})
        pd.DataFrame(out).to_csv(os.path.join(res, "channel_split_rho.csv"), index=False)
        print(pd.DataFrame(out).round(3).to_string(index=False))
    print(t[["space_id", "W", "W_nav", "W_disc", "nav_share", "replay_over_faiss"]].round(2).to_string(index=False))


def _pair(db, qa, qb, names, target, n_queries):
    index = _index(db)
    rows = []
    for name, q in zip(names, (qa, qb)):
        ef = ef_for_target(index, db, q, target)
        if ef is None:
            rows.append({"query_type": name, "reaches_target": False})
            continue
        r = decompose(db, q, ef, index=index, n_queries=n_queries)
        r.pop("per_query_W"), r.pop("per_query_nav")
        rows.append({"query_type": name, "reaches_target": True, "target": target, **r})
    return rows


def mode_crossmodal(cfg, target, n_queries):
    paths = Paths(cfg)
    d = os.path.join(paths.out, "crossmodal")
    from ravi.utils import l2n

    db, qi, qt = (l2n(np.load(os.path.join(d, f))) for f in ("base.npy", "query_img.npy", "query_txt.npy"))
    rows = _pair(db, qi, qt, ("image queries", "text queries"), target, n_queries)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(paths.out, "results", "channel_split_p2.csv"), index=False)
    print(t.round(2).to_string(index=False))


def mode_text(cfg, target, n_queries, n_held=2000, seed=0):
    paths = Paths(cfg)
    rows = []
    for spec in cfg["models"]:
        xb, xq, _, _ = load_native(paths, spec["name"])
        xb, xq = np.asarray(xb, dtype=np.float32), np.asarray(xq, dtype=np.float32)
        rng = np.random.default_rng(seed)
        held = np.sort(rng.choice(len(xb), min(n_held, len(xb) // 10), replace=False))
        mask = np.ones(len(xb), bool)
        mask[held] = False
        log.info(f"[channels] {spec['name']}")
        for r in _pair(xb[mask], xq, xb[held], ("natural queries", "held-out documents"), target, n_queries):
            rows.append({"model": spec["name"], **r})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(paths.out, "results", "channel_split_text.csv"), index=False)
    print(t[["model", "query_type", "W", "W_nav", "W_disc", "nav_share"]].round(2).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--mode", choices=["spaces", "crossmodal", "text"], required=True)
    ap.add_argument("--target", type=float, default=0.9)
    ap.add_argument("--n_queries", type=int, default=1000)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    {"spaces": mode_spaces, "crossmodal": mode_crossmodal, "text": mode_text}[a.mode](cfg, a.target, a.n_queries)


if __name__ == "__main__":
    main()
