"""Every number of the text workload (Sections 11.6 and 11.7 of the survey) from one results folder of a text run.

Usage: python paper/text_numbers.py results_text_fiqa text_numbers.json
Reads bench.csv, geometry.csv, quality.csv, survey_geometry_cards.csv, survey_p4p5_heads.csv, text_p2.csv, text_budget.csv and channel_split_text.csv.
The search work is interpolated exactly as in paper/analyse.py, so that the values are comparable with the image workload.
"""
import itertools, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata, binomtest

R = sys.argv[1]
OUT = sys.argv[2]
b = pd.read_csv(f"{R}/bench.csv"); b = b[b.k == 10]
g = pd.read_csv(f"{R}/geometry.csv")
q = pd.read_csv(f"{R}/quality.csv")
cards = pd.read_csv(f"{R}/survey_geometry_cards.csv")
SHORT = {"sentence-transformers/all-MiniLM-L6-v2": "MiniLM-L6", "BAAI/bge-small-en-v1.5": "bge-small", "intfloat/e5-small-v2": "e5-small",
         "thenlper/gte-small": "gte-small", "BAAI/bge-base-en-v1.5": "bge-base", "sentence-transformers/all-mpnet-base-v2": "mpnet-base"}
ORDER = list(SHORT)
out = {}

def interp_curve(r, n, t):
    o = np.argsort(n); r, n = np.asarray(r)[o], np.asarray(n)[o]
    if r.max() < t: return np.nan, False
    if r[0] >= t: return float(n[0]), True
    j = int(np.argmax(r >= t)); f = (t - r[j-1]) / (r[j] - r[j-1])
    return float(np.exp(np.log(n[j-1]) + f * (np.log(n[j]) - np.log(n[j-1])))), False

def cost(t, kind, basis="recall"):
    rows = []
    for (sid, seed), s in b[b["index"] == kind].groupby(["space_id", "seed"]):
        v, ub = interp_curve(s[basis].values, s["ndis"].values, t)
        rows.append({"space_id": sid, "seed": seed, "ndis": v, "ub": ub})
    d = pd.DataFrame(rows)
    return d.groupby("space_id").agg(ndis=("ndis", "mean"), sd=("ndis", "std"), ub=("ub", "max")).reset_index().merge(g, on="space_id")

def perm(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); rx, ry = rankdata(x), rankdata(y)
    r = np.corrcoef(rx, ry)[0, 1]
    null = np.array([np.corrcoef(rx, np.array(p))[0, 1] for p in itertools.permutations(ry)])
    return float(r), float(np.mean(np.abs(null) >= abs(r) - 1e-12))

def boot(d):
    rng = np.random.default_rng(0); ms = d.model.unique(); vals = []
    for _ in range(5000):
        dd = pd.concat([d[d.model == m] for m in rng.choice(ms, len(ms))])
        if dd.qlid_median.nunique() > 3: vals.append(spearmanr(dd.qlid_median, dd.ndis).correlation)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

# ---- costs ----
C = {(k, t): cost(t, k) for k in ("hnsw", "ivf") for t in (0.9, 0.95)}
nc = {}
for (k, t), d in C.items():
    nat = d[d.reduction == "native"].set_index("model"); p256 = d[(d.reduction == "pca") & (d.dim == 256)].set_index("model")
    nc[f"{k}@{t}"] = {SHORT[m]: [round(nat.loc[m, "ndis"]), round(p256.loc[m, "ndis"])] for m in ORDER}
    nc[f"{k}@{t}_range"] = [round(nat.ndis.max() / nat.ndis.min(), 2), round(p256.ndis.max() / p256.ndis.min(), 2)]
    nc[f"{k}@{t}_max_seed_sd"] = [round(float(nat.sd.max()), 1), round(float(p256.sd.max()), 1)]
    nc[f"{k}@{t}_upper_bounds"] = int(nat.ub.sum() + p256.ub.sum())
    nc[f"{k}@{t}_cheapest_native"] = SHORT[nat.ndis.idxmin()]; nc[f"{k}@{t}_dearest_native"] = SHORT[nat.ndis.idxmax()]
out["native_cost"] = nc

# ---- P1 ----
P1 = {}
for (k, t), d in C.items():
    for space, dd in (("pca256", d[(d.reduction == "pca") & (d.dim == 256)]), ("native", d[d.reduction == "native"])):
        r, p = perm(dd.qlid_median, dd.ndis); P1[f"{k}@{t}:{space}:across6"] = [round(r, 3), round(p, 4)]
    d256 = d[d.dim == 256]
    P1[f"{k}@{t}:pooled24"] = [round(spearmanr(d256.qlid_median, d256.ndis).correlation, 3)] + [round(v, 2) for v in boot(d256)]
    P1[f"{k}@{t}:within"] = {SHORT[m]: round(spearmanr(x.qlid_median, x.ndis).correlation, 2) for m, x in d256.groupby("model")}
    P1[f"{k}@{t}:pooled_upper_bounds"] = int(d256.ub.sum())
# the operating-point version of the survey tables (no interpolation)
p1d = pd.read_csv(f"{R}/survey_p1.csv"); x = p1d[p1d.space == "pca256"]
r, p = perm(x.qlid_median, x.hnsw_ndis); P1["grid_rule:pca256"] = [round(r, 3), round(p, 4)]
x = p1d[p1d.space == "native"]; r, p = perm(x.qlid_median, x.hnsw_ndis); P1["grid_rule:native"] = [round(r, 3), round(p, 4)]
out["P1"] = P1

# ---- P2 (text_p2.csv and the channel split) ----
p2 = pd.read_csv(f"{R}/text_p2.csv")
P2 = {}
for m in ORDER:
    n = p2[(p2.model == m) & (p2.query_type == "natural queries")].iloc[0]; h = p2[(p2.model == m) & (p2.query_type == "held-out documents")].iloc[0]
    P2[SHORT[m]] = {"shift_natural": round(float(n.qshift_nn), 2), "shift_held": round(float(h.qshift_nn), 2),
                    "ratio@0.9": round(float(n["ndis@0.9"] / h["ndis@0.9"]), 2), "ratio@0.95": round(float(n["ndis@0.95"] / h["ndis@0.95"]), 2),
                    "qlid_natural": round(float(n.qlid_median), 1), "qlid_held": round(float(h.qlid_median), 1)}
out["P2"] = P2
cs = pd.read_csv(f"{R}/channel_split_text.csv")
nat = cs[cs.query_type == "natural queries"].set_index("model"); hel = cs[cs.query_type == "held-out documents"].set_index("model")
CS = {"rows": {}}
for m in ORDER:
    CS["rows"][SHORT[m]] = {"ef": int(nat.loc[m, "ef"]),
        "W_held": round(hel.loc[m, "W"]), "W_nat": round(nat.loc[m, "W"]), "nav_held": round(hel.loc[m, "W_nav"]), "nav_nat": round(nat.loc[m, "W_nav"]),
        "disc_held": round(hel.loc[m, "W_disc"]), "disc_nat": round(nat.loc[m, "W_disc"]), "share_held": round(100 * hel.loc[m, "nav_share"]), "share_nat": round(100 * nat.loc[m, "nav_share"]),
        "d_nav_pct": round(100 * (nat.loc[m, "W_nav"] / hel.loc[m, "W_nav"] - 1)), "d_disc_pct": round(100 * (nat.loc[m, "W_disc"] / hel.loc[m, "W_disc"] - 1)),
        "d_W_pct": round(100 * (nat.loc[m, "W"] / hel.loc[m, "W"] - 1), 1), "replay_nat": round(nat.loc[m, "replay_over_faiss"], 4), "replay_held": round(hel.loc[m, "replay_over_faiss"], 4)}
gq = cards.set_index("model").qlid_median
for nm, d in (("natural", nat), ("held", hel)):
    CS[f"rho_disc_qlid_{nm}"] = round(spearmanr(d.loc[ORDER, "W_disc"], gq[ORDER])[0], 3)
    CS[f"rho_nav_qlid_{nm}"] = round(spearmanr(d.loc[ORDER, "W_nav"], gq[ORDER])[0], 3)
    CS[f"rho_W_qlid_{nm}"] = round(spearmanr(d.loc[ORDER, "W"], gq[ORDER])[0], 3)
    CS[f"share_range_{nm}"] = [round(100 * d.nav_share.min()), round(100 * d.nav_share.max())]
    CS[f"nav_range_{nm}"] = [round(d.W_nav.min()), round(d.W_nav.max())]
    CS[f"disc_range_{nm}"] = [round(d.W_disc.min()), round(d.W_disc.max())]
CS["replay_range"] = [round(float(cs.replay_over_faiss.min()), 4), round(float(cs.replay_over_faiss.max()), 4)]
out["channels"] = CS

# ---- P3 ----
P3 = {"ceiling": {SHORT[m]: {int(dd): round(float(q[(q.model == m) & (q.reduction == "pca") & (q.dim == dd)]["reduction_recall@10"].iloc[0]), 3) for dd in (64, 128, 256)} for m in ORDER}}
P3["rho_lid_fid256"] = round(spearmanr(cards.qlid_median, cards.rr10_pca256).correlation, 3)
e2e = {t: cost(t, "hnsw", "e2e_recall") for t in (0.8, 0.9)}
P3["e2e_feasible"] = {f"{t}": {SHORT[m]: [int(v) for v in sorted(d[(d.model == m) & d.ndis.notna()].dim)] for m in ORDER} for t, d in e2e.items()}
d8 = e2e[0.8]
for m in ORDER:
    x = d8[d8.model == m]
    if x.ndis.notna().sum() > 1:
        xs = x[x.ndis.notna()].copy(); xs["work"] = xs.ndis * xs.dim
        P3[f"work@0.8:{SHORT[m]}"] = {int(r.dim) if r.reduction != "native" or True else 0: [r.reduction, int(r.dim), round(r.ndis), round(r.work)] for r in xs.itertuples()}
out["P3"] = P3

# ---- P4 / P5 ----
d = C[("hnsw", 0.9)]; d256 = d[d.dim == 256].set_index(["model", "reduction"]); qq = q.set_index("space_id")
agree = 0; rows = []
for m in ORDER:
    base = d256.loc[(m, "head_rank")]
    for red in ("head_hub", "head_koleo"):
        y = d256.loc[(m, red)]; dq, dn = y.qlid_median - base.qlid_median, y.ndis - base.ndis
        agree += int(np.sign(dq) == np.sign(dn))
        rr = qq.loc[y.space_id, "reduction_recall@10"] - qq.loc[base.space_id, "reduction_recall@10"]
        rows.append({"enc": SHORT[m], "head": red, "d_hub_skew": round(y.hub_skew - base.hub_skew, 2), "d_qlid": round(dq, 2), "d_rc": round(y.rc_q10 - base.rc_q10, 3),
                     "d_ndis_pct": round(100 * dn / base.ndis, 1), "d_ceiling": round(rr, 3)})
P45 = {"rows": rows, "sign_agreement": [agree, 12, round(binomtest(agree, 12, 0.5).pvalue, 4)]}
df = pd.DataFrame(rows)
for red in ("head_hub", "head_koleo"):
    x = df[df["head"] == red]
    P45[red] = {c: [int((x[c] > 0).sum()), int((x[c] < 0).sum()), round(float(x[c].mean()), 3), round(float(x[c].min()), 3), round(float(x[c].max()), 3)] for c in ("d_hub_skew", "d_qlid", "d_rc", "d_ndis_pct", "d_ceiling")}
pr = {}
for m in ORDER:
    pr[SHORT[m]] = [round(float(qq.loc[d256.loc[(m, 'pca')].space_id, 'reduction_recall@10']), 3), round(float(qq.loc[d256.loc[(m, 'head_rank')].space_id, 'reduction_recall@10']), 3)]
P45["pca_vs_rank_ceiling"] = pr
out["P45"] = P45

# ---- budget ----
tb = pd.read_csv(f"{R}/text_budget.csv")
BUD = {"exact": {SHORT[m]: round(float(tb[(tb.model == m) & (tb.kind == "exact") & (tb.space.str.startswith("native"))].ndcg10.iloc[0]), 3) for m in ORDER}, "budget": {}, "min_ndis": {}}
for B, M in ((300, 512), (300, 4096), (600, 1024), (600, 4096), (1200, 1024), (1200, 4096)):
    vals = {}
    for m in ORDER:
        x = tb[(tb.model == m) & (tb.kind == "hnsw") & (tb.ndis <= B) & (tb.dim * 4 <= M)]
        vals[SHORT[m]] = round(float(x.ndcg10.max()), 3) if len(x) else None
    BUD["budget"][f"B{B}_M{M}"] = vals
for m in ORDER:
    BUD["min_ndis"][SHORT[m]] = round(float(tb[(tb.model == m) & (tb.kind == "hnsw")].ndis.min()))
for key in ("B600_M1024", "B600_M4096", "B1200_M4096"):
    v = BUD["budget"][key]; loss = {k: round(100 * (1 - v[k] / BUD["exact"][k]), 1) for k in v if v[k] is not None}
    BUD[f"loss_{key}"] = loss
    BUD[f"rho_loss_qlid_{key}"] = round(spearmanr([loss[SHORT[m]] for m in ORDER], [gq[m] for m in ORDER])[0], 3)
out["budget"] = BUD

# ---- cards ----
cd = cards.set_index("model")
out["cards"] = {SHORT[m]: {k: (round(float(cd.loc[m, k]), 3) if pd.notna(cd.loc[m, k]) else None) for k in
                ["native_dim", "twonn_id", "lid_median", "qlid_median", "rc_q10", "hub_skew", "aniso_meancos", "aniso_top1", "clus_qerr", "qshift_nn",
                 "rr10_pca256", "rr10_pca128", "rr10_pca64", "rr10_sq8", "rr10_sq4", "rr10_bin1"]} for m in ORDER}
nat9 = C[("hnsw", 0.9)]; ivf9 = C[("ivf", 0.9)]
for m in ORDER:
    out["cards"][SHORT[m]]["hnsw_native@0.9"] = round(float(nat9[(nat9.model == m) & (nat9.reduction == "native")].ndis.iloc[0]))
    out["cards"][SHORT[m]]["ivf_native@0.9"] = round(float(ivf9[(ivf9.model == m) & (ivf9.reduction == "native")].ndis.iloc[0]))
# overshoot of index recall over fidelity (same statement as the image workload)
e2e_over = 0; tot = 0; mx = 0
fid = q.set_index("space_id")["reduction_recall@10"]
for r in b.itertuples():
    if r.space_id in fid.index and pd.notna(r.e2e_recall):
        tot += 1; ov = r.e2e_recall - fid[r.space_id]
        if ov > 1e-9: e2e_over += 1; mx = max(mx, ov)
out["e2e_over_fidelity"] = [e2e_over, tot, round(mx, 4)]
out["points"] = [{"enc": SHORT[m], "red": red, "qlid": round(float(y.qlid_median), 2), "ndis": round(float(y.ndis), 1), "ub": bool(y.ub)} for (m, red), y in d256.iterrows()]
json.dump(out, open(OUT, "w"), indent=1, default=float)
print("written", OUT)
