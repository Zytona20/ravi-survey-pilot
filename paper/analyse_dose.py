"""Dose-response of the KoLeo and hubness heads (P4 and P5).

Usage:  python paper/analyse_dose.py runs/colab_dose/results  [out_dir]
Reads survey_p4p5_heads.csv written by `python -m ravi survey` and writes
  dose_response.csv   one row per weight, averaged over the six encoders
  dose_response.tex   a LaTeX table (label tab:dose) ready to paste into the survey
  dose_summary.txt    the statements the data support, with counts, so that the text matches the numbers
"""
import re
import sys

import numpy as np
import pandas as pd

RES = sys.argv[1] if len(sys.argv) > 1 else "runs/colab_dose/results"
OUT = sys.argv[2] if len(sys.argv) > 2 else RES
ORIG = {"head_koleo": 1.0, "head_hub": 3.0}   # weights of the original study


def weight_of(name):
    if name in ORIG:
        return ORIG[name]
    m = re.search(r"_w([0-9p]+)$", name)
    return float(m.group(1).replace("p", ".")) if m else np.nan


def family_of(name):
    return "koleo" if name.startswith("head_koleo") else "hub" if name.startswith("head_hub") else "rank"


h = pd.read_csv(f"{RES}/survey_p4p5_heads.csv")
h["family"] = h["reduction"].map(family_of)
h["weight"] = h["reduction"].map(weight_of)
ref = h[h.reduction == "head_rank"].set_index("model")
rows = []
for red, g in h[h.family.isin(["koleo", "hub"])].groupby("reduction"):
    d = {"reduction": red, "family": family_of(red), "weight": weight_of(red), "n_enc": 0}
    pct, dl, dh, dq, df = [], [], [], [], []
    for _, r in g.iterrows():
        if r.model not in ref.index:
            continue
        b = ref.loc[r.model]
        if np.isfinite(r.hnsw_ndis) and np.isfinite(b.hnsw_ndis):
            pct.append(100.0 * (r.hnsw_ndis / b.hnsw_ndis - 1.0))
            dl.append(r.qlid_median - b.qlid_median)
            dh.append(r.hub_skew - b.hub_skew)
            dq.append(r["label_p@10"] - b["label_p@10"])
            df.append(r["reduction_recall@10"] - b["reduction_recall@10"])
    if pct:
        d.update(n_enc=len(pct), work_pct=float(np.mean(pct)), work_pct_min=float(np.min(pct)), work_pct_max=float(np.max(pct)),
                 n_work_up=int(np.sum(np.array(pct) > 0)), d_qlid=float(np.mean(dl)), d_hubskew=float(np.mean(dh)),
                 d_precision=float(np.mean(dq)), d_fidelity=float(np.mean(df)),
                 n_lid_up=int(np.sum(np.array(dl) > 0)), n_hub_down=int(np.sum(np.array(dh) < 0)))
        rows.append(d)
t = pd.DataFrame(rows).sort_values(["family", "weight"]).reset_index(drop=True)
t.to_csv(f"{OUT}/dose_response.csv", index=False)

# LaTeX table
fam_name = {"koleo": "KoLeo head", "hub": "Hubness head"}
lines = [r"\begin{table}[!ht]", r"\caption{Dose--Response of the Two Regularizers, Relative to the Ranking Head}", r"\label{tab:dose}",
         r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
         r"\textbf{Head} & \textbf{Weight} & \textbf{HNSW work} & \textbf{Encoders} & \textbf{$\Delta$ query LID} & \textbf{$\Delta$ skewness} & \textbf{$\Delta$ precision}\\",
         r" & & (mean change, range) & (work up) & & of $O_{10}$ & @10\\", r"\midrule"]
for fam in ("koleo", "hub"):
    for _, r in t[t.family == fam].iterrows():
        mark = r"$^{\dagger}$" if r.reduction in ORIG else ""
        lines.append(f"{fam_name[fam]} & {r.weight:g}{mark} & {r.work_pct:+.1f}\\% ({r.work_pct_min:+.0f} to {r.work_pct_max:+.0f}) & "
                     f"{int(r.n_work_up)}/{int(r.n_enc)} & {r.d_qlid:+.2f} & {r.d_hubskew:+.2f} & {r.d_precision:+.3f}\\\\")
    lines.append(r"\addlinespace[2pt]")
lines += [r"\bottomrule", r"\end{tabular}",
          r"\tablenote{Mean over six encoders of the change relative to the ranking head (weight 0) at 256 dimensions, HNSW distance evaluations at index recall@10 $=0.9$ in percent, with the range over encoders in parentheses. $^{\dagger}$ weight used in the original study.}",
          r"\end{table}"]
open(f"{OUT}/dose_response.tex", "w").write("\n".join(lines) + "\n")

# statements the data support
from scipy.stats import spearmanr
s = []
for fam, label in (("koleo", "KoLeo"), ("hub", "hubness")):
    g = t[t.family == fam].sort_values("weight")
    if len(g) < 3:
        continue
    rho, p = spearmanr(g.weight, g.work_pct)
    s.append(f"{label}: mean change in HNSW work by weight " + ", ".join(f"{w:g}: {v:+.1f}%" for w, v in zip(g.weight, g.work_pct))
             + f". Spearman between weight and mean change {rho:+.2f} (n={len(g)} weights).")
    s.append(f"{label}: encoders with higher work, by weight " + ", ".join(f"{w:g}: {int(a)}/{int(n)}" for w, a, n in zip(g.weight, g.n_work_up, g.n_enc)) + ".")
    s.append(f"{label}: mean change in query LID by weight " + ", ".join(f"{w:g}: {v:+.2f}" for w, v in zip(g.weight, g.d_qlid)) + ".")
    s.append(f"{label}: mean change in skewness of O10 by weight " + ", ".join(f"{w:g}: {v:+.2f}" for w, v in zip(g.weight, g.d_hubskew)) + ".")
    s.append(f"{label}: mean change in class precision@10 by weight " + ", ".join(f"{w:g}: {v:+.3f}" for w, v in zip(g.weight, g.d_precision)) + ".")
open(f"{OUT}/dose_summary.txt", "w").write("\n".join(s) + "\n")
print("\n".join(s))
print(f"\nwritten: {OUT}/dose_response.csv, dose_response.tex, dose_summary.txt")
