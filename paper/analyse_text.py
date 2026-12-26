"""Experiment B, step 4: collect the text results into one LaTeX table and a summary of what the data show.

Usage:  python paper/analyse_text.py runs/colab_text_fiqa/results  FiQA
Reads survey_geometry_cards.csv, survey_p1_correlations.csv, survey_p3.csv, text_p2.csv, text_budget.csv.
Writes text_cards.tex (label tab:text-<name>) and text_summary.txt.
"""
import sys

import numpy as np
import pandas as pd

RES = sys.argv[1]
NAME = sys.argv[2] if len(sys.argv) > 2 else "text"
short = lambda m: m.split("/")[-1]  # noqa: E731
cards = pd.read_csv(f"{RES}/survey_geometry_cards.csv")
cards["m"] = cards.model.map(short)
cols = [("native_dim", "Dim.", "{:.0f}"), ("qlid_median", "Query LID", "{:.1f}"), ("rc_q10", "Query RC$_{10}$", "{:.2f}"),
        ("hub_skew", "Skew $O_{10}$", "{:.2f}"), ("aniso_meancos", "Mean cos.", "{:.2f}"), ("qshift_nn", "Shift", "{:.2f}"),
        ("rr10_pca256", "Fid. PCA256", "{:.2f}"), ("rr10_pca64", "Fid. PCA64", "{:.2f}"), ("hnsw_ndis", "HNSW work", "{:,.0f}")]
cols = [c for c in cols if c[0] in cards]
bud = pd.read_csv(f"{RES}/text_budget.csv") if len(sys.argv) < 4 or sys.argv[3] != "--no-budget" else pd.DataFrame()
lines = [r"\begin{table}[!ht]", rf"\caption{{Geometry Cards of Six Text Embedding Models on {NAME}}}", rf"\label{{tab:text-{NAME.lower()}}}",
         r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}l" + "c" * (len(cols) + 1) + r"@{}}", r"\toprule",
         r"\textbf{Model} & " + " & ".join(f"\\textbf{{{c[1]}}}" for c in cols) + r" & \textbf{nDCG@10}\\", r"\midrule"]
sm = {}
if len(bud):
    ex = bud[(bud.kind == "exact") & (bud.space.str.startswith("native"))].set_index("model").ndcg10
else:
    ex = pd.Series(dtype=float)
for _, r in cards.iterrows():
    vals = [c[2].format(r[c[0]]) if np.isfinite(r[c[0]]) else "--" for c in cols]
    nd = f"{ex.get(r.model, np.nan):.3f}" if r.model in ex.index else "--"
    lines.append(short(r.model).replace("_", r"\_") + " & " + " & ".join(vals) + f" & {nd}\\\\")
lines += [r"\bottomrule", r"\end{tabular}",
          r"\tablenote{Same estimators as Table~\ref{tab:pilot-cards}. Fid.\ is the end-to-end recall@10 of exact search after PCA. HNSW work is the number of distance evaluations per query at index recall@10 $=0.9$. nDCG@10 is for exact search in the native space.}",
          r"\end{table}"]
open(f"{RES}/text_cards_{NAME.lower()}.tex", "w").write("\n".join(lines) + "\n")

s = [f"== {NAME} =="]
p1 = pd.read_csv(f"{RES}/survey_p1_correlations.csv")
for _, r in p1[(p1.predictor == "qlid_median") & (p1.cost == "hnsw_ndis")].iterrows():
    s.append(f"P1 ({r.space}): Spearman between median query LID and HNSW work over {int(r.n_backbones)} encoders: {r.spearman:.2f}, permutation p {r.p_perm:.3f}")
p3 = pd.read_csv(f"{RES}/survey_p3.csv")
for (m, t), g in p3[p3["index"] == "hnsw"].groupby(["model", "target"]):
    pass
fid = cards[["m", "rr10_pca256", "rr10_pca128", "rr10_pca64"]] if "rr10_pca256" in cards else pd.DataFrame()
if len(fid):
    s.append("Fidelity (end-to-end recall@10 of exact search after PCA), per model:\n" + fid.round(3).to_string(index=False))
try:
    p2 = pd.read_csv(f"{RES}/text_p2.csv")
    p2["m"] = p2.model.map(short)
    w = p2.pivot(index="m", columns="query_type", values=["ndis@0.9", "qshift_nn", "qlid_median"])
    ratio = w[("ndis@0.9", "natural queries")] / w[("ndis@0.9", "held-out documents")]
    s.append("P2 on text, work of natural queries divided by work of held-out documents at recall 0.9, per model:\n" + ratio.round(2).to_string())
    s.append("Shift ratio, natural queries: " + ", ".join(f"{k} {v:.2f}" for k, v in w[("qshift_nn", "natural queries")].items()))
    s.append("Shift ratio, held-out documents: " + ", ".join(f"{k} {v:.2f}" for k, v in w[("qshift_nn", "held-out documents")].items()))
except FileNotFoundError:
    pass
if len(bud):
    s.append("Quality at a search budget (nDCG@10 of HNSW results, best admissible space; B in distance evaluations, M in bytes per vector):")
    for B, M in [(300, 512), (300, 4096), (600, 1024)]:
        row = {}
        for m, g in bud[bud.kind == "hnsw"].groupby("model"):
            ok = g[(g.ndis <= B) & (4 * g.dim <= M)]
            row[short(m)] = round(float(ok.ndcg10.max()), 3) if len(ok) else None
        s.append(f"  B={B}, M={M}: {row}")
    order_exact = ex.sort_values(ascending=False).index.map(short).tolist()
    s.append("Ranking under exact native search: " + " > ".join(order_exact))
open(f"{RES}/text_summary_{NAME.lower()}.txt", "w").write("\n".join(s) + "\n")
print("\n".join(s))
