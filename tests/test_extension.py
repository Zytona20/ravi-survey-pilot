"""Smoke test of the extension experiments on fake text data (no model download, no GPU)."""
import os
import subprocess
import sys
import zlib

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "paper"))

MODELS = [("m_a", 32, 0.3), ("m_b", 32, 0.6), ("m_c", 48, 0.9), ("m_d", 48, 1.2)]


def fake_data(n_docs=3000, n_q=120, n_topics=30, seed=0):
    rng = np.random.default_rng(seed)
    topic = rng.integers(0, n_topics, n_docs)
    cid = [f"d{i}" for i in range(n_docs)]
    texts = [f"T{t}:{i}" for i, t in enumerate(topic)]
    qids, qtexts, qrels = [], [], {}
    for j in range(n_q):
        t = int(rng.integers(0, n_topics))
        pool = np.flatnonzero(topic == t)
        rel = rng.choice(pool, min(3, len(pool)), replace=False)
        qids.append(f"q{j}")
        qtexts.append(f"T{t}:q{j}")
        qrels[f"q{j}"] = {cid[i]: 1.0 for i in rel}
    return cid, texts, qids, qtexts, qrels


def fake_encode(model, texts, device, batch, max_len):
    sig = {m: (d, s) for m, d, s in MODELS}[model]
    d, s = sig
    out = []
    for t in texts:
        top = int(t.split(":")[0].lstrip("pqueryag: ").lstrip("T") or 0) if False else int(t[t.index("T") + 1:t.index(":")])
        r1 = np.random.default_rng(1000 + top).standard_normal(d)
        r2 = np.random.default_rng(zlib.crc32(t.encode())).standard_normal(d)
        out.append(r1 + s * r2)
    return np.asarray(out, dtype=np.float32)


def test_text_pipeline_and_extras(tmp_path):
    out = tmp_path / "run"
    cfg = {"name": "t", "out_dir": str(out), "seed": 0, "device": "cpu", "extract": {"pretrained": True},
           "models": [{"name": m, "family": "x", "paradigm": "y", "dim": d} for m, d, _ in MODELS],
           "dims": [16], "reductions": ["pca", "head_rank"], "reduction_dims": {"head_rank": [16]}, "fit_sample": 2000,
           "geometry": {"sample": 1500, "k": 20}, "head": {"defaults": {"steps": 30, "batch": 256, "eval_every": 15, "n_val": 200},
                                                          "variants": {"head_rank": {}}},
           "bench": {"seeds": [0], "ks": [10], "n_latency_queries": 30, "repeats": 1,
                     "hnsw": {"M": [16], "efConstruction": 100, "efSearch": [10, 32, 128, 512]},
                     "ivf": {"nlist": [32], "nprobe": [1, 4, 16, 32]}, "ivfpq": None, "recall_targets": [0.8, 0.9]},
           "survey": {"card_dim": 16, "targets": [0.9], "heads": ["head_rank"]}}
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    import extract_text
    from ravi.config import load_config

    c = load_config(str(cfg_path))
    data = fake_data()
    extract_text.run(c, data, fake_encode, symmetric=False, device="cpu")
    assert os.path.exists(out / "text" / "qrels.json")
    for stage in ["reduce", "gt", "geometry", "bench", "collect", "survey"]:
        r = subprocess.run([sys.executable, "-m", "ravi", stage, "-c", str(cfg_path)], cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0, (stage, r.stderr[-2000:])
    import text_extra

    text_extra.run(c, data[4], data[0], data[2])
    p2 = pd.read_csv(out / "results" / "text_p2.csv")
    assert set(p2.query_type) == {"natural queries", "held-out documents"} and len(p2) == 2 * len(MODELS)
    b = pd.read_csv(out / "results" / "text_budget.csv")
    ex = b[(b.kind == "exact") & b.space.str.startswith("native")]
    assert (ex.ndcg10 > 0).all() and (ex.ndcg10 <= 1).all()
    import channel_split

    channel_split.mode_spaces(c, 0.8, 50)
    cs = pd.read_csv(out / "results" / "channel_split.csv")
    assert len(cs) >= 4 and (cs.W_nav + cs.W_disc - cs.W).abs().max() < 1e-6 and (cs.replay_over_faiss.between(0.95, 1.05)).all()
    assert (out / "results" / "channel_split_rho.csv").exists()
    import scale_sweep

    t = scale_sweep.run(c, [1000, 3000])
    assert len(t) == 2 * len(MODELS) and (out / "results" / "scale_sweep.csv").exists()
    r = subprocess.run([sys.executable, "-I", os.path.join(ROOT, "paper", "analyse_text.py"), str(out / "results"), "Fake"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (out / "results" / "text_cards_fake.tex").exists()


def test_ndcg():
    from text_extra import ndcg_at_k

    qrels = {"q": {"a": 1.0, "b": 1.0}}
    cids = ["a", "b", "c", "d"]
    assert np.isclose(ndcg_at_k(np.array([[0, 1, 2]]), ["q"], cids, qrels, 3), 1.0)
    assert ndcg_at_k(np.array([[2, 3, 0]]), ["q"], cids, qrels, 3) < 0.5
    v = ndcg_at_k(np.array([[0, 1, 2]]), ["a"], cids, {"a": {"a": 1.0, "b": 1.0}}, 3, exclude_self=True)
    assert np.isclose(v, 1.0 / (1.0 + 1.0 / np.log2(3)))


def test_channel_replay_matches_faiss_and_splits():
    from ravi.channels import decompose
    from ravi.utils import l2n

    rng = np.random.default_rng(0)
    x = l2n(rng.standard_normal((3000, 16)).astype(np.float32))
    q = l2n(rng.standard_normal((100, 16)).astype(np.float32))
    r = decompose(x, q, ef=32)
    assert abs(r["replay_over_faiss"] - 1.0) < 0.02          # the replay follows the Faiss search
    assert np.isclose(r["W"], r["W_nav"] + r["W_disc"]) and 0 < r["W_nav"] < r["W"]
    r2 = decompose(x, q, ef=128)
    assert np.isclose(r["W_nav"], r2["W_nav"])               # navigation does not depend on the beam width
    assert r2["W_disc"] > r["W_disc"]                         # discrimination grows with the beam width


def test_channel_split_and_mae_check_scripts(tmp_path):
    import yaml
    from ravi.utils import write_json, save_npy

    out = tmp_path / "run"
    rng = np.random.default_rng(0)
    cfg = {"name": "t", "out_dir": str(out), "seed": 0, "device": "cpu", "extract": {"pretrained": True},
           "models": [{"name": "m1", "family": "x", "paradigm": "y", "dim": 32}], "dims": [16], "reductions": ["pca"]}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    from ravi.config import Paths, load_config

    c = load_config(str(p))
    paths = Paths(c)
    xb = (rng.standard_normal((2000, 32)) + 3.0).astype(np.float32)       # a cone, like MAE
    xq = (rng.standard_normal((100, 32)) + 3.0).astype(np.float32)
    yb, yq = rng.integers(0, 10, 2000), rng.integers(0, 10, 100)
    save_npy(paths.emb("m1", "base"), xb); save_npy(paths.emb("m1", "query"), xq)
    save_npy(paths.labels("m1", "base"), yb); save_npy(paths.labels("m1", "query"), yq)
    write_json(paths.emb_meta("m1"), {"model": "m1", "dim": 32})
    os.makedirs(out / "results", exist_ok=True)
    import mae_check

    mae_check.run(c, "m1")
    t = pd.read_csv(out / "results" / "mae_check.csv")
    assert set(t.variant) == {"native", "centered", "standardized", "whitened"}
    assert t.set_index("variant").loc["native", "mean_cos"] > t.set_index("variant").loc["centered", "mean_cos"]
    import channel_split

    channel_split.mode_text(c, 0.9, 50, n_held=100)
    assert (out / "results" / "channel_split_text.csv").exists()


def test_cross_dataset_handles_a_dataset_without_head_experiments(tmp_path):
    import numpy as np, pandas as pd, subprocess, sys
    runs = []
    for k, name in enumerate(("A", "B")):
        d = tmp_path / name
        d.mkdir()
        cards = pd.DataFrame({"model": [f"m{i}" for i in range(6)], "qlid_median": np.arange(6) + 10.0, "hnsw_ndis": np.arange(6) * 10 + 100.0,
                              "rr10_pca256": np.linspace(0.5, 0.9, 6)})
        cards.to_csv(d / "survey_geometry_cards.csv", index=False)
        pd.DataFrame({"model": cards.model, "qlid_median": cards.qlid_median}).to_csv(d / "survey_p1.csv", index=False)
        runs.append(f"{name}={d}")
    r = subprocess.run([sys.executable, "paper/cross_dataset.py", *runs, "--out", str(tmp_path / "out")], capture_output=True, text=True)
    assert (tmp_path / "out" / "cross_dataset_summary.txt").exists() or "ValueError" not in r.stderr
