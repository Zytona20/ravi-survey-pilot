"""Experiment B, step 1: embed a BEIR corpus with six public text embedding models.

Writes the native embeddings in the layout that the ravi pipeline reads, so that the stages
reduce, gt, geometry, bench, collect and survey run unchanged on text:

    <emb_dir>/<safe model name>/base.npy, query.npy, meta.json
    <out_dir>/text/ids.json      corpus ids, query ids, per-model prefixes
    <out_dir>/text/qrels.json    {query id: {corpus id: relevance}} for the sampled queries

Usage (Colab, GPU):
    python paper/extract_text.py -c configs/colab_text_fiqa.yaml  --dataset fiqa  --n_query 648
    python paper/extract_text.py -c configs/colab_text_quora.yaml --dataset quora --n_query 5000

Models and their prefixes follow the model cards (e5 needs "query: " and "passage: ", bge needs an instruction
on the query side of asymmetric tasks). Datasets are the public BEIR copies on the Hugging Face hub.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ravi.config import Paths, load_config  # noqa: E402
from ravi.utils import ensure_dir, l2n, log, save_npy, write_json  # noqa: E402

BGE_Q = "Represent this sentence for searching relevant passages: "
# model -> (query prefix, document prefix) for an ASYMMETRIC task (question -> passage)
PREFIX = {
    "sentence-transformers/all-MiniLM-L6-v2": ("", ""),
    "BAAI/bge-small-en-v1.5": (BGE_Q, ""),
    "intfloat/e5-small-v2": ("query: ", "passage: "),
    "thenlper/gte-small": ("", ""),
    "BAAI/bge-base-en-v1.5": (BGE_Q, ""),
    "sentence-transformers/all-mpnet-base-v2": ("", ""),
}
# for a SYMMETRIC task (Quora duplicates) the same prefix is used on both sides
SYMMETRIC = {"intfloat/e5-small-v2": ("query: ", "query: "), "BAAI/bge-small-en-v1.5": ("", ""), "BAAI/bge-base-en-v1.5": ("", "")}


def _load_hf(name: str):
    import datasets

    corpus = datasets.load_dataset(f"BeIR/{name}", "corpus", split="corpus")
    queries = datasets.load_dataset(f"BeIR/{name}", "queries", split="queries")
    qrels = datasets.load_dataset(f"BeIR/{name}-qrels", split="test")
    cid = [str(x) for x in corpus["_id"]]
    texts = [((t or "") + " " + (x or "")).strip() for t, x in zip(corpus["title"], corpus["text"])]
    qtext = dict(zip([str(x) for x in queries["_id"]], queries["text"]))
    rel: dict[str, dict[str, float]] = {}
    for q, c, s in zip(qrels["query-id"], qrels["corpus-id"], qrels["score"]):
        if float(s) > 0:
            rel.setdefault(str(q), {})[str(c)] = float(s)
    return cid, texts, qtext, rel


def _load_beir_pkg(name: str):
    """Fallback: the official `beir` package (pip install beir) downloads the original zip files."""
    from beir import util
    from beir.datasets.data_loader import GenericDataLoader

    url = f"https://public.ukp.da.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
    folder = util.download_and_unzip(url, "beir_data")
    corpus, queries, qrels = GenericDataLoader(folder).load(split="test")
    cid = [str(c) for c in corpus]
    texts = [((corpus[c].get("title") or "") + " " + (corpus[c].get("text") or "")).strip() for c in corpus]
    rel = {str(q): {str(c): float(s) for c, s in d.items() if float(s) > 0} for q, d in qrels.items()}
    rel = {q: d for q, d in rel.items() if d}
    return cid, texts, {str(q): t for q, t in queries.items()}, rel


def load_beir(name: str, n_query: int, max_docs: int | None, seed: int):
    """Corpus texts, ids, sampled test queries and their qrels (Hugging Face copy first, the beir package as fallback)."""
    try:
        cid, texts, qtext_all, rel = _load_hf(name)
    except Exception as e:  # noqa: BLE001
        log.info(f"[text] Hugging Face copy of {name} not usable ({type(e).__name__}: {e}); trying the beir package")
        cid, texts, qtext_all, rel = _load_beir_pkg(name)
    qids = sorted(q for q in rel if q in qtext_all)
    rng = np.random.default_rng(seed)
    if len(qids) > n_query:
        qids = sorted(rng.choice(qids, n_query, replace=False).tolist())
    if max_docs and len(texts) > max_docs:  # only for quick tests: keep the relevant documents
        keep = set(c for q in qids for c in rel[q])
        idx = [i for i, c in enumerate(cid) if c in keep]
        rest = [i for i, c in enumerate(cid) if c not in keep]
        idx += rng.permutation(rest)[: max(0, max_docs - len(idx))].tolist()
        idx = sorted(idx)
        cid, texts = [cid[i] for i in idx], [texts[i] for i in idx]
    return cid, texts, qids, [qtext_all[q] for q in qids], {q: rel[q] for q in qids}


def st_encode(model_name: str, texts, device: str, batch_size: int, max_len: int):
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(model_name, device=device)
    m.max_seq_length = max_len
    if device.startswith("cuda"):
        m.half()
    x = m.encode(list(texts), batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=True)
    return np.asarray(x, dtype=np.float32)


def run(cfg: dict, data, encode, symmetric: bool, device: str, batch_size: int = 256, max_len: int = 256):
    """`data` = (corpus ids, corpus texts, query ids, query texts, qrels), `encode(model, texts, device, batch, max_len)`."""
    paths = Paths(cfg)
    cid, texts, qids, qtexts, qrels = data
    tdir = ensure_dir(os.path.join(paths.out, "text"))
    write_json(os.path.join(tdir, "qrels.json"), qrels)
    prefixes = {}
    for spec in cfg["models"]:
        name = spec["name"]
        if os.path.exists(paths.emb_meta(name)):
            log.info(f"[text] {name}: done, skipping")
            continue
        qp, dp = (SYMMETRIC.get(name) if symmetric and name in SYMMETRIC else
                  (PREFIX[name][1], PREFIX[name][1]) if symmetric else PREFIX.get(name, ("", "")))
        prefixes[name] = [qp, dp]
        log.info(f"[text] {name}: {len(texts)} documents, {len(qtexts)} queries, prefixes {qp!r} / {dp!r}")
        xb = encode(name, [dp + t for t in texts], device, batch_size, max_len)
        xq = encode(name, [qp + t for t in qtexts], device, batch_size, max_len)
        save_npy(paths.emb(name, "base"), xb.astype(np.float32))
        save_npy(paths.emb(name, "query"), xq.astype(np.float32))
        write_json(paths.emb_meta(name), {"model": name, "dim": int(xb.shape[1]), "n_base": len(xb), "n_query": len(xq),
                                          "synthetic": False, "dataset": cfg.get("name"), "prefix_query": qp, "prefix_doc": dp,
                                          **{k: spec.get(k) for k in ("family", "paradigm")}})
    write_json(os.path.join(tdir, "ids.json"), {"corpus_ids": cid, "query_ids": qids, "prefixes": prefixes})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--dataset", required=True, help="BEIR dataset name on the hub, e.g. fiqa or quora")
    ap.add_argument("--n_query", type=int, default=1000)
    ap.add_argument("--max_docs", type=int, default=None, help="quick test only")
    ap.add_argument("--symmetric", action="store_true", help="queries and documents are the same kind of text (Quora)")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--max_len", type=int, default=256)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    from ravi.utils import pick_device

    run(cfg, load_beir(a.dataset, a.n_query, a.max_docs, cfg["seed"]), st_encode, a.symmetric,
        pick_device(cfg["device"]), a.batch_size, a.max_len)


if __name__ == "__main__":
    main()
