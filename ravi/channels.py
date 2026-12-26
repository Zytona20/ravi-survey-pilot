"""Operational estimators of the navigation and discrimination channels of the four-channel lens (survey, Section 5.1).

An HNSW search is replayed on the graph that Faiss built, in Python, and every distance evaluation is attributed by the
first-hit rule:

  W(q)       all distance evaluations of the search at a given efSearch (descent through the upper layers plus the beam search
             on the bottom layer),
  W_nav(q)   the evaluations made before the search first evaluates a vector of N_k^g(q), the exact k nearest neighbours of q
             in the searched space (the evaluation that reaches the first neighbour is not counted),
  W_disc(q)  W(q) - W_nav(q), the evaluations spent once the neighbourhood has been reached.

The replay follows the Faiss search (greedy descent with one candidate on the upper layers, beam search of width efSearch on
layer 0). `compare_with_faiss` reports the ratio of the replayed total to the count Faiss reports, which should be close to one.
The split is a convention and not a property of the algorithm (Section 5.1, "Where the channels interact").
"""
from __future__ import annotations

import heapq

import numpy as np


class Graph:
    """Neighbour lists of a Faiss IndexHNSWFlat, read from its arrays."""

    def __init__(self, index):
        import faiss

        h = index.hnsw
        self.levels = faiss.vector_to_array(h.levels)          # level count of every node (max level + 1)
        self.offsets = faiss.vector_to_array(h.offsets)
        self.neighbors = faiss.vector_to_array(h.neighbors)
        self.cum = faiss.vector_to_array(h.cum_nneighbor_per_level)
        self.entry = int(h.entry_point)
        self.max_level = int(h.max_level)

    def nbrs(self, node: int, level: int) -> np.ndarray:
        a = int(self.offsets[node]) + int(self.cum[level])
        b = int(self.offsets[node]) + int(self.cum[level + 1])
        v = self.neighbors[a:b]
        neg = np.flatnonzero(v < 0)
        return v[: int(neg[0])] if len(neg) else v


def replay_search(db: np.ndarray, g: Graph, q: np.ndarray, ef: int, targets: set) -> tuple[int, int]:
    """Returns (W, W_nav) of one query. `db` rows are unit vectors, similarity is the inner product."""
    ndis = 0
    first_hit = None                      # evaluations made before the first target was evaluated
    ep = g.entry
    s_ep = float(db[ep] @ q)
    ndis += 1
    if ep in targets:
        first_hit = 0
    for lev in range(g.max_level, 0, -1):
        while True:
            nb = g.nbrs(ep, lev)
            if len(nb) == 0:
                break
            s = db[nb] @ q
            if first_hit is None:
                for j, v in enumerate(nb):
                    if int(v) in targets:
                        first_hit = ndis + j
                        break
            ndis += len(nb)
            j = int(np.argmax(s))
            if s[j] > s_ep:
                ep, s_ep = int(nb[j]), float(s[j])
            else:
                break
    visited = {ep}
    cand = [(-s_ep, ep)]                  # max-heap on similarity
    res = [(s_ep, ep)]                    # min-heap on similarity, at most ef entries
    while cand:
        ns, c = heapq.heappop(cand)
        if len(res) >= ef and -ns < res[0][0]:
            break
        nb = g.nbrs(c, 0)
        nb = np.array([v for v in nb if int(v) not in visited], dtype=np.int64)
        if len(nb) == 0:
            continue
        s = db[nb] @ q
        if first_hit is None:
            for j, v in enumerate(nb):
                if int(v) in targets:
                    first_hit = ndis + j
                    break
        ndis += len(nb)
        for v, sv in zip(nb.tolist(), s.tolist()):
            visited.add(v)
            if len(res) < ef or sv > res[0][0]:
                heapq.heappush(cand, (-sv, v))
                heapq.heappush(res, (sv, v))
                if len(res) > ef:
                    heapq.heappop(res)
    if first_hit is None:                 # the search never evaluated a target: all work counts as navigation
        first_hit = ndis
    return ndis, int(first_hit)


def decompose(db: np.ndarray, xq: np.ndarray, ef: int, index=None, k: int = 10, M: int = 16, efc: int = 200,
              n_queries: int | None = None, seed: int = 0) -> dict:
    """Mean W, W_nav and W_disc over the queries at one efSearch, plus the Faiss count for comparison."""
    import faiss

    from .knn import exact_knn

    db = np.ascontiguousarray(db, dtype=np.float32)
    xq = np.ascontiguousarray(xq, dtype=np.float32)
    if n_queries and len(xq) > n_queries:
        xq = xq[np.random.default_rng(seed).choice(len(xq), n_queries, replace=False)]
    if index is None:
        index = faiss.IndexHNSWFlat(db.shape[1], M, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = efc
        index.add(db)
    g = Graph(index)
    gt, _ = exact_knn(db, xq, k)
    W, N = [], []
    for i in range(len(xq)):
        w, n = replay_search(db, g, xq[i], ef, set(gt[i].tolist()))
        W.append(w)
        N.append(n)
    W, N = np.array(W, dtype=float), np.array(N, dtype=float)
    index.hnsw.efSearch = int(ef)
    faiss.cvar.hnsw_stats.reset()
    index.search(xq, k)
    faiss_ndis = faiss.cvar.hnsw_stats.ndis / len(xq)
    return {"ef": int(ef), "W": float(W.mean()), "W_nav": float(N.mean()), "W_disc": float((W - N).mean()),
            "nav_share": float(N.mean() / W.mean()), "faiss_ndis": float(faiss_ndis),
            "replay_over_faiss": float(W.mean() / max(faiss_ndis, 1e-9)), "n_queries": int(len(xq)),
            "per_query_W": W, "per_query_nav": N}
