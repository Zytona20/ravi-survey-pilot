"""Reproduces two numbers added to the revised survey from the released measurements.
Usage: python3 -I paper_checks.py path/to/results   (the folder with bench.csv and quality.csv)
1. In how many measurements the end-to-end recall of an index exceeds the neighborhood fidelity of its space.
2. The quality-at-a-search-budget table (class precision@10 of HNSW results).
"""
import sys, pandas as pd
R = sys.argv[1] if len(sys.argv) > 1 else "results"
b = pd.read_csv(f"{R}/bench.csv"); q = pd.read_csv(f"{R}/quality.csv")
q = q.rename(columns={"reduction_recall@10": "fid", "label_p@10": "labp"})

# 1. fidelity versus measured end-to-end recall (k=10, compact spaces, mean over the two seeds)
m = b.merge(q[["space_id", "fid"]], on="space_id")
m = m[m["index"].isin(["hnsw", "ivf"]) & (m.k == 10) & (m.reduction != "native")]
g = m.groupby(["space_id", "model", "index", "search_param", "search_value"]).agg(e=("e2e_recall", "mean"), fid=("fid", "first")).reset_index()
g["d"] = g.e - g.fid
x = g[g.d > 1e-9]
print("measurements:", len(g), " exceeding fidelity:", len(x))
for name, sub in [("MAE", x[x.model.str.contains("mae")]), ("other encoders", x[~x.model.str.contains("mae")])]:
    print(f"  {name}: {len(sub)} cases, largest excess {sub.d.max():.4f}")

# 2. quality at a search budget (HNSW, k=10, native and PCA 256/128/64)
h = b[(b["index"] == "hnsw") & (b.k == 10)].copy()
h = h[(h.reduction == "native") | ((h.reduction == "pca") & h.dim.isin([256, 128, 64]))]
h = h.groupby(["model", "space_id", "dim", "search_value"]).agg(ndis=("ndis", "mean"), labp=("label_p", "mean")).reset_index()
exact = q[q.reduction == "native"].set_index("model").labp
print("\nmodel, exact native, then Q(B=300,M=512), Q(B=300,M=4096), Q(B=600,M=1024)")
for model in exact.index:
    row = [f"{exact[model]:.3f}"]
    for B, M in [(300, 512), (300, 4096), (600, 1024)]:
        s = h[(h.model == model) & (h.ndis <= B) & (4 * h.dim <= M)]
        row.append(f"{s.labp.max():.3f}" if len(s) else "--")
    print(model, *row)
