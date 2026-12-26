"""Experiment G: does the picture hold across datasets? (reviewers: "single dataset", "generality", "independent observations")

Combines the survey outputs of several runs (one folder of results per dataset or workload) into one table and tests each
prediction across datasets instead of inside one.

Usage:  python paper/cross_dataset.py Food-101=runs/colab_survey/results FiQA=runs/colab_text_fiqa/results Tiny-ImageNet=runs/colab_image2/results [--out DIR]

For every dataset it reads bench.csv and geometry.csv (P1, with the same interpolation as paper/analyse.py, so that the Food-101 value equals the 0.94 of the paper), survey_p4p5_heads.csv (P4, P5) and survey_geometry_cards.csv (P3).
  P1  Spearman between the median query LID and HNSW work over the encoders (PCA-256 spaces), per dataset.
      Across datasets: a stratified permutation test (ranks are normalised and shuffled only inside a dataset, so that datasets are never mixed).
      No Fisher-z average or interval is given, because with six encoders per dataset and correlations near 1 it would be unreliable.
      Reports the number of datasets whose correlation has the same sign.
  P3  Range of the neighbourhood fidelity of PCA-256 over the encoders.
  P4  Mean change of hubness skewness and of HNSW work for the hubness head against the ranking head, per dataset.
  P5  Same for the KoLeo head, with the number of encoders whose work rises.
Output: cross_dataset.csv, cross_dataset.tex (label tab:crossdata) and cross_dataset_summary.txt in --out (default: current folder).
"""
from __future__ import annotations

import argparse
import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr


def read(path, name):
    f = os.path.join(path, name)
    return pd.read_csv(f) if os.path.exists(f) else None


def interp_curve(r, n, t):
    """distance evaluations to reach index recall t, log-linear between the two bracketing settings (same rule as paper/analyse.py)."""
    o = np.argsort(n)
    r, n = np.asarray(r)[o], np.asarray(n)[o]
    if r.max() < t:
        return np.nan
    if r[0] >= t:
        return float(n[0])
    j = int(np.argmax(r >= t))
    f = (t - r[j - 1]) / (r[j] - r[j - 1])
    return float(np.exp(np.log(n[j - 1]) + f * (np.log(n[j]) - np.log(n[j - 1]))))


def space_costs(res, target=0.9):
    """HNSW work per space at index recall@10 = target (interpolated, mean over seeds) merged with the geometry table."""
    b, g = read(res, "bench.csv"), read(res, "geometry.csv")
    if b is None or g is None:
        return None
    b = b[(b.k == 10) & (b["index"] == "hnsw")]
    rows = [{"space_id": sid, "ndis": interp_curve(s["recall"].values, s["ndis"].values, target)}
            for (sid, _), s in b.groupby(["space_id", "seed"])]
    return pd.DataFrame(rows).groupby("space_id").ndis.mean().reset_index().merge(g, on="space_id")


def exact_perm_p(x, y, max_n=8):
    """Two-sided exact permutation p of the Spearman correlation (all n! orderings; asymptotic p above max_n)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    r0 = spearmanr(x, y)[0]
    if len(x) > max_n:
        return float(spearmanr(x, y)[1])
    rx, ry = rankdata(x), rankdata(y)
    null = np.array([np.corrcoef(rx, np.array(q))[0, 1] for q in itertools.permutations(ry)])
    return float(np.mean(np.abs(null) >= abs(r0) - 1e-12))


def p1_one(res, target=0.9):
    """Median query LID against HNSW work at index recall@10 = target over the encoders reduced to 256 dimensions with PCA."""
    c = space_costs(res, target)
    if c is None:
        return None
    d = c[(c.reduction == "pca") & (c.dim == 256)].dropna(subset=["qlid_median", "ndis"])
    if len(d) < 4:
        return None
    r = spearmanr(d.qlid_median, d.ndis)[0]
    return {"n": len(d), "rho": float(r), "p": exact_perm_p(d.qlid_median, d.ndis), "x": d.qlid_median.to_numpy(), "y": d.ndis.to_numpy()}


def stratified_perm(items, n_perm=20000, seed=0):
    """Pearson correlation of within-dataset normalised ranks, p-value by shuffling inside each dataset."""
    rng = np.random.default_rng(seed)
    xs = [rankdata(i["x"]) / len(i["x"]) for i in items]
    ys = [rankdata(i["y"]) / len(i["y"]) for i in items]
    X, Y = np.concatenate(xs), np.concatenate(ys)
    obs = float(np.corrcoef(X, Y)[0, 1])
    cnt = 0
    for _ in range(n_perm):
        Yp = np.concatenate([rng.permutation(y) for y in ys])
        if abs(np.corrcoef(X, Yp)[0, 1]) >= abs(obs) - 1e-12:
            cnt += 1
    return obs, (cnt + 1) / (n_perm + 1)


def fisher(items):
    z = np.array([np.arctanh(np.clip(i["rho"], -0.999, 0.999)) for i in items])
    w = np.array([max(i["n"] - 3, 1) for i in items], float)
    m = float((z * w).sum() / w.sum())
    se = float(1 / np.sqrt(w.sum()))
    return float(np.tanh(m)), float(np.tanh(m - 1.96 * se)), float(np.tanh(m + 1.96 * se))


def head_effect(res, head, target=0.9):
    """Change of HNSW work (interpolated, as in paper/analyse.py), hubness skew and query LID of a head against the ranking head."""
    c = space_costs(res, target)
    if c is None:
        return None
    d = c[c.dim == 256].set_index(["model", "reduction"])
    models = [m for m in d.index.get_level_values(0).unique() if (m, "head_rank") in d.index and (m, head) in d.index]
    if not models:
        return None
    base = pd.DataFrame([d.loc[(m, "head_rank")] for m in models], index=models)
    h = pd.DataFrame([d.loc[(m, head)] for m in models], index=models)
    dw = (h.ndis / base.ndis - 1) * 100
    dq = h.qlid_median - base.qlid_median
    return {"n": len(models), "d_work_pct": float(dw.mean()), "d_work_min": float(dw.min()), "d_work_max": float(dw.max()),
            "n_up": int((dw > 0).sum()), "d_skew": float((h.hub_skew - base.hub_skew).mean()),
            "d_qlid": float(dq.mean()), "n_qlid_up": int((dq > 0).sum()), "n_agree": int((np.sign(dq) == np.sign(dw)).sum())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="Name=results_folder")
    ap.add_argument("--out", default=".")
    a = ap.parse_args(argv)
    rows, items = [], []
    for spec in a.runs:
        name, _, path = spec.partition("=")
        p1 = p1_one(path)
        cards = read(path, "survey_geometry_cards.csv")
        row = {"dataset": name}
        if p1:
            row.update({"n_encoders": p1["n"], "p1_rho": p1["rho"], "p1_p": p1["p"]})
            items.append({**p1, "name": name})
        if cards is not None and "rr10_pca256" in cards:
            row.update({"fid_pca256_min": float(cards.rr10_pca256.min()), "fid_pca256_max": float(cards.rr10_pca256.max())})
        for head, tag in (("head_hub", "p4"), ("head_koleo", "p5")):
            e = head_effect(path, head)
            if e:
                row.update({f"{tag}_d_work_pct": e["d_work_pct"], f"{tag}_d_work_min": e["d_work_min"], f"{tag}_d_work_max": e["d_work_max"],
                            f"{tag}_n_up": e["n_up"], f"{tag}_n": e["n"], f"{tag}_d_skew": e["d_skew"], f"{tag}_d_qlid": e["d_qlid"],
                            f"{tag}_n_qlid_up": e["n_qlid_up"], f"{tag}_n_agree": e["n_agree"]})
        rows.append(row)
    t = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    t.to_csv(os.path.join(a.out, "cross_dataset.csv"), index=False)
    S = ["== Across datasets =="]
    if len(items) >= 2:
        sr, sp = stratified_perm(items, n_perm=200000)
        same = sum(np.sign(i["rho"]) == np.sign(sr) for i in items)
        S.append(f"P1: per-dataset rho = " + ", ".join(f"{i['name']} {i['rho']:.2f} (n={i['n']}, exact permutation p = {i['p']:.3f})" for i in items))
        S.append(f"P1: stratified rank correlation = {sr:.2f}, permutation p {'< 0.001' if sp < 0.001 else '= ' + format(sp, '.3f')} (ranks shuffled only inside each dataset, {200000:,} permutations)")
        S.append(f"P1: {same} of {len(items)} datasets have the same sign as the stratified correlation")
    else:
        S.append("P1: " + ", ".join(f"{i['name']} rho = {i['rho']:.2f} (n={i['n']}, exact permutation p = {i['p']:.3f})" for i in items) + ". A combined estimate needs at least two datasets.")
    for tag, nm in (("p4", "hubness head"), ("p5", "KoLeo head")):
        c = f"{tag}_d_work_pct"
        if c in t:
            S.append(f"{tag.upper()} ({nm} against ranking head): mean change in HNSW work per dataset = " +
                     ", ".join(f"{r.dataset} {r[c]:+.0f}% ({int(r[tag + '_n_up'])}/{int(r[tag + '_n'])} up)" for _, r in t.dropna(subset=[c]).iterrows()))
    if "p4_n_agree" in t and "p5_n_agree" in t:
        both = t.dropna(subset=["p4_n_agree", "p5_n_agree"])     # datasets without head experiments (Quora) have no such column values
        if len(both):
            S.append("Sign agreement between the change of query LID and the change of HNSW work over both heads: " + ", ".join(
                f"{r.dataset} {int(r.p4_n_agree + r.p5_n_agree)}/{int(r.p4_n + r.p5_n)}" for _, r in both.iterrows()))
    if "fid_pca256_min" in t:
        S.append("P3: fidelity of PCA-256 (min to max over encoders) = " + ", ".join(f"{r.dataset} {r.fid_pca256_min:.2f}-{r.fid_pca256_max:.2f}" for _, r in t.dropna(subset=['fid_pca256_min']).iterrows()))
    open(os.path.join(a.out, "cross_dataset_summary.txt"), "w").write("\n".join(S) + "\n")
    L = [r"\begin{table}[!ht]", r"\caption{Predictions Across Datasets}", r"\label{tab:crossdata}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabularx}{\columnwidth}{@{}lccYYY@{}}", r"\toprule",
         r"\textbf{Dataset} & \textbf{P1 $\rho$ ($p$)} & \textbf{PCA-256 fidelity} & \textbf{P4 work change (up)} & \textbf{P5 work change (up)} & \textbf{LID--work sign agreement}\\", r"\midrule"]
    for _, r in t.iterrows():
        def has(c):
            return c in r and pd.notna(r[c])
        p1 = f"{r.p1_rho:.2f} ({r.p1_p:.3f})" if has("p1_rho") else "--"
        fid = f"{r.fid_pca256_min:.2f}--{r.fid_pca256_max:.2f}" if has("fid_pca256_min") else "--"
        p4 = f"{r.p4_d_work_pct:+.0f}\\% ({int(r.p4_n_up)}/{int(r.p4_n)})".replace("-", "$-$") if has("p4_d_work_pct") else "--"
        p5 = f"{r.p5_d_work_pct:+.0f}\\% ({int(r.p5_n_up)}/{int(r.p5_n)})".replace("-", "$-$") if has("p5_d_work_pct") else "--"
        ag = f"{int(r.p4_n_agree + r.p5_n_agree)}/{int(r.p4_n + r.p5_n)}" if has("p4_n_agree") and has("p5_n_agree") else "--"
        L.append(f"{r.dataset} & {p1} & {fid} & {p4} & {p5} & {ag}\\\\")
    L += [r"\bottomrule", r"\end{tabularx}",
          r"\tablenote{P1 is the Spearman correlation between the median query LID and HNSW work at index recall@10 $=0.9$ over the encoders reduced to 256 dimensions with PCA, with the exact permutation $p$-value. P4 and P5 give the mean change of HNSW work of the hubness and the KoLeo head against the ranking head, and in brackets the number of encoders whose work rises. The last column counts the head interventions in which the change of work has the sign of the change of query LID.}",
          r"\end{table}"]
    open(os.path.join(a.out, "cross_dataset.tex"), "w").write("\n".join(L) + "\n")
    print("\n".join(S))
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
