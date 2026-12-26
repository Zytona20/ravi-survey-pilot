"""System cost of the pilot indexes: build time, index size, single-thread throughput and latency at the first efSearch
that reaches index recall@10 = 0.9 (reviewers: "no latency, throughput, memory, construction cost, variability").

Usage:  python paper/system_cost.py results [out_dir]      (the folder with bench.csv and env.json)
Writes system_cost.csv and system_cost.tex (label tab:syscost). Timings come from a shared cloud machine, so they are indicative
only, and the table reports the spread over the two seeds.
"""
import sys

import numpy as np
import pandas as pd

R = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else R
b = pd.read_csv(f"{R}/bench.csv")
h = b[(b["index"] == "hnsw") & (b.k == 10)].copy()
h = h[(h.reduction == "native") | ((h.reduction == "pca") & (h.dim == 256))]
rows = []
for (model, red, seed), g in h.groupby(["model", "reduction", "seed"]):
    ok = g[g.recall >= 0.9].sort_values("search_value")
    if not len(ok):
        continue
    r = ok.iloc[0]
    rows.append({"model": model, "space": "native" if red == "native" else "PCA 256", "seed": seed, "ef": r.search_value, "ndis": r.ndis,
                 "build_s": r.build_time_s, "index_mb": r.index_bytes / 1e6, "bytes_per_vec": r.bytes_per_vec, "qps_1t": r.qps_1t,
                 "lat_p50_ms": r.lat_p50_ms, "lat_p99_ms": r.lat_p99_ms})
t = pd.DataFrame(rows)
s = t.groupby(["model", "space"]).agg(ef=("ef", "max"), ndis=("ndis", "mean"), build_s=("build_s", "mean"), build_s_diff=("build_s", lambda x: x.max() - x.min()),
                                      index_mb=("index_mb", "mean"), qps_1t=("qps_1t", "mean"), qps_diff=("qps_1t", lambda x: x.max() - x.min()),
                                      lat_p99_ms=("lat_p99_ms", "mean")).reset_index()
s.to_csv(f"{OUT}/system_cost.csv", index=False)
order = ["vit_base_patch14_dinov2", "vit_base_patch16_clip", "convnext", "vit_base_patch16_224.augreg", "resnet50", "vit_base_patch16_224.mae"]
name = lambda m: ("DINOv2 ViT-B/14" if "dinov2" in m else "CLIP ViT-B/16" if "clip" in m else "ConvNeXt-B" if "convnext" in m else
                  "ResNet-50" if "resnet" in m else "MAE ViT-B/16" if "mae" in m else "ViT-B/16")
s["key"] = s.model.map(lambda m: next(i for i, o in enumerate(order) if m.startswith(o)))
s = s.sort_values(["key", "space"], ascending=[True, False])
L = [r"\begin{table}[!ht]", r"\caption{System Cost of the HNSW Indexes at Index Recall@10 $=0.9$}", r"\label{tab:syscost}", r"\scriptsize",
     r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
     r"\textbf{Encoder} & \textbf{Space} & \textbf{efSearch} & \textbf{Build (s)} & \textbf{Index (MB)} & \textbf{Queries/s, 1 thread} & \textbf{p99 latency (ms)}\\", r"\midrule"]
for _, r in s.iterrows():
    L.append(f"{name(r.model)} & {r.space} & {r.ef:.0f} & {r.build_s:.0f} & {r.index_mb:.0f} & {r.qps_1t:,.0f} & {r.lat_p99_ms:.2f}\\\\")
L += [r"\bottomrule", r"\end{tabular}",
      r"\tablenote{HNSW with $M=16$ and efConstruction $=200$ on 75,750 vectors, mean over two seeds, at the smallest efSearch of the grid that reaches index recall@10 of 0.9 (the larger value of the two seeds is shown). Timings come from a shared virtualized cloud machine and are indicative only. The seeds differ by at most " +
      f"{s.build_s_diff.max():.1f}~s in build time and {s.qps_diff.max():,.0f} queries per second in throughput." + r"}", r"\end{table}"]
open(f"{OUT}/system_cost.tex", "w").write("\n".join(L) + "\n")
print(s.round(2).to_string(index=False))
