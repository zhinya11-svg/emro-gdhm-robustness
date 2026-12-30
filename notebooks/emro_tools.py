"""Tools for the EMRO DHT analysis (Steps 3 to 8).

This file holds, unchanged, the functions that the project's analysis script uses:
the scoring recipe (Step 4), the Monte Carlo and Sobol sensitivity analysis (Step 4),
the balance index (Step 5), the partial order (Step 6) and the phase rules (Step 3).
Notebook Step 8 imports them so the code is not repeated.

Set  emro_tools.WEIGHT_SCHEME = "dirichlet"  for unrestricted domain weights, and back to "pm50" afterwards.
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
SEED = 20261026
N_BASE = 2 ** 16          # Saltelli base sample size
N_BOOT = 1000             # bootstrap resamples for sensitivity-index intervals

DOMAINS = ["Leadership and governance", "Strategy and investment",
           "Legislation, policy and compliance", "Workforce",
           "Standards and interoperability", "Infrastructure", "Services and applications"]

long = pd.read_csv(DATA / "gdhm_emro_long.csv", dtype={"indicator_code": str, "year": str})
items = (long[["indicator_id", "indicator_code", "indicator_name", "domain_id"]]
         .drop_duplicates("indicator_code").sort_values("indicator_id").reset_index(drop=True))
items["core"] = items.indicator_code.str.fullmatch(r"\d+")
CODES = items.indicator_code.tolist()
DOM_OF = items.domain_id.to_numpy() - 1          # 0-based domain index per item
CORE = items.core.to_numpy()

GROUPS = {"Item set": [0], "Aggregation level": [1], "Domain weights": list(range(2, 9)),
          "Aggregation function": [9], "Missing-item rule": [10]}
K = 11
WEIGHT_SCHEME = "pm50"


def load_set(path):
    w = pd.read_csv(path, dtype={"year": str})
    w.columns = [str(c) for c in w.columns]
    X = w[CODES].to_numpy(dtype=float)          # countries x 31 items, NaN = not scored
    return w[["iso3", "country", "year", "status"]].reset_index(drop=True), X


def domain_scores(X, item_mask, missing):
    Xs = X.copy()
    if missing == "floor1":
        Xs = np.where(np.isnan(Xs), 1.0, Xs)
    D = np.full((X.shape[0], 7), np.nan)
    for d in range(7):
        cols = item_mask & (DOM_OF == d)
        D[:, d] = np.nanmean(Xs[:, cols], axis=1)
    return D


def aggregate(V, w, how):
    """V: units x components on the 1-5 phase scale; w: weights summing to 1 per row or vector."""
    w = np.broadcast_to(w, V.shape)
    ok = ~np.isnan(V)
    w = np.where(ok, w, 0.0)
    w = w / w.sum(axis=1, keepdims=True)
    V0 = np.where(ok, V, 0.0)
    if how == "AM":
        return (w * V0).sum(axis=1)
    if how == "GM":
        return np.exp((w * np.log(np.where(ok, V, 1.0))).sum(axis=1))
    if how == "AMPI":                       # adjusted Mazziotta-Pareto index, goalposts 1 and 5
        R = (V0 - 1.0) / 4.0 * 60.0 + 70.0
        M = (w * R).sum(axis=1)
        S = np.sqrt((w * (R - M[:, None]) ** 2).sum(axis=1))
        return M - S * (S / M)
    raise ValueError(how)


def to_phase_scale(c, how):
    """Express a composite on the 1-5 phase scale (AMPI is defined on 70-130)."""
    return 1.0 + (c - 70.0) / 60.0 * 4.0 if how == "AMPI" else c


def composite(X, item_set="core", structure="two_stage", w=None, how="AM", missing="available"):
    mask = CORE if item_set == "core" else np.ones_like(CORE, dtype=bool)
    if structure == "two_stage":
        D = domain_scores(X, mask, missing)
        w = np.full(7, 1 / 7) if w is None else w
        return aggregate(D, w, how)
    Xs = X[:, mask].copy()
    if missing == "floor1":
        Xs = np.where(np.isnan(Xs), 1.0, Xs)
    return aggregate(Xs, np.full(Xs.shape[1], 1 / Xs.shape[1]), how)


def ranks(c):
    return rankdata(-c, method="average")


def decode(u):
    item_set = "core" if u[0] < 0.5 else "all"
    structure = "two_stage" if u[1] < 0.5 else "single"
    if WEIGHT_SCHEME == "dirichlet":
        e = -np.log(np.clip(u[2:9], 1e-12, 1.0))
        w = e / e.sum()                               # uniform on the simplex (Dirichlet 1)
    else:
        v = 0.5 + u[2:9]                              # each weight within +/-50% of 1/7
        w = v / v.sum()
    how = "AM" if u[9] < 1 / 3 else ("GM" if u[9] < 2 / 3 else "AMPI")
    missing = "available" if u[10] < 0.5 else "floor1"
    return item_set, structure, w, how, missing


def run_model(X, U, ref_rank):
    n = U.shape[0]
    R = np.empty((n, X.shape[0]))
    C = np.empty((n, X.shape[0]))
    HOW = []
    for i in range(n):
        item_set, structure, w, how, missing = decode(U[i])
        c = composite(X, item_set, structure, w, how, missing)
        R[i] = ranks(c)
        C[i] = to_phase_scale(c, how)
        HOW.append(how)
    shift = np.abs(R - ref_rank).mean(axis=1)
    return R, shift, C


def sobol(fA, fB, fABs, rng):
    """Saltelli (2010) first-order and Jansen total-order estimators with bootstrap 95% intervals."""
    def est(idx):
        a, b = fA[idx], fB[idx]
        V = np.var(np.concatenate([a, b]), ddof=1)
        out = {}
        for g, fab in fABs.items():
            ab = fab[idx]
            out[g] = (np.mean(b * (ab - a)) / V, 0.5 * np.mean((a - ab) ** 2) / V)
        return out
    n = len(fA)
    point = est(np.arange(n))
    boots = [est(rng.integers(0, n, n)) for _ in range(N_BOOT)]
    rows = []
    for g in fABs:
        s = np.array([b[g][0] for b in boots]); t = np.array([b[g][1] for b in boots])
        rows.append({"factor": g, "S1": point[g][0], "S1_lo": np.percentile(s, 2.5), "S1_hi": np.percentile(s, 97.5),
                     "ST": point[g][1], "ST_lo": np.percentile(t, 2.5), "ST_hi": np.percentile(t, 97.5)})
    return pd.DataFrame(rows)


def uncertainty_analysis(meta, X, label, rng, published_phase=None):
    ref = composite(X)
    ref_rank = ranks(ref)
    A = rng.random((N_BASE, K)); B = rng.random((N_BASE, K))
    RA, sA, CA = run_model(X, A, ref_rank)
    RB, sB, CB = run_model(X, B, ref_rank)
    RAB, sAB = {}, {}
    for g, cols in GROUPS.items():
        AB = A.copy(); AB[:, cols] = B[:, cols]
        RAB[g], sAB[g], _ = run_model(X, AB, ref_rank)
    R_all = np.vstack([RA, RB]); C_all = np.vstack([CA, CB]); s_all = np.concatenate([sA, sB])

    # rank distributions
    rows = []
    for j, r in meta.iterrows():
        rr = R_all[:, j]
        row = {"iso3": r.iso3, "country": r.country, "reference_rank": ref_rank[j],
               "median_rank": np.median(rr), "p05": np.percentile(rr, 5), "p95": np.percentile(rr, 95),
               "p_reference_rank": np.mean(np.isclose(rr, ref_rank[j]))}
        for k in range(1, X.shape[0] + 1):
            row[f"p_rank_{k}"] = np.mean((rr >= k - 0.5) & (rr < k + 0.5))   # tied ranks count at the nearest position
        if published_phase is not None:
            ph = np.ceil(np.round(C_all[:, j], 9))
            row["published_phase"] = published_phase[j]
            row["p_same_phase"] = np.mean(ph == published_phase[j])
            row["p_lower_phase"] = np.mean(ph < published_phase[j])
            row["p_higher_phase"] = np.mean(ph > published_phase[j])
        rows.append(row)
    rankdist = pd.DataFrame(rows)

    sens_shift = sobol(sA, sB, sAB, rng); sens_shift["output"] = "Mean absolute rank shift"
    sens_country = []
    for j, r in meta.iterrows():
        d = sobol(RA[:, j], RB[:, j], {g: RAB[g][:, j] for g in GROUPS}, rng)
        d["output"] = f"Rank of {r.country}"
        sens_country.append(d)
    sens = pd.concat([sens_shift] + sens_country, ignore_index=True)
    summary = {"label": label, "n_units": int(X.shape[0]), "n_base": N_BASE,
               "n_model_runs": int(N_BASE * (len(GROUPS) + 2)),
               "mean_rank_shift_mean": float(s_all.mean()),
               "mean_rank_shift_p95": float(np.percentile(s_all, 95)),
               "share_runs_reference_order": float(np.mean(np.all(np.isclose(R_all, ref_rank), axis=1))),
               "share_runs_with_tied_ranks": float(np.mean(np.any(R_all % 1 != 0, axis=1)))}
    return rankdist, sens, summary


def partial_order(meta, D):
    n = len(meta)
    names = meta.country.tolist()
    geq = np.array([[np.all(D[a] >= D[b] - 1e-9) for b in range(n)] for a in range(n)])
    dom = geq & ~geq.T                                     # strict dominance a > b
    equiv = geq & geq.T & ~np.eye(n, dtype=bool)
    comparable = dom | dom.T | equiv
    pairs = n * (n - 1) // 2
    n_comp = int(np.triu(comparable, 1).sum())
    cover = dom.copy()
    for a, b in zip(*np.where(dom)):
        if any(dom[a, c] and dom[c, b] for c in range(n)):
            cover[a, b] = False
    exts = [p for p in itertools.permutations(range(n))
            if all(p.index(a) < p.index(b) for a, b in zip(*np.where(dom)))]
    pos = np.array([[e.index(i) + 1 for i in range(n)] for e in exts])   # 1 = top
    avg_height = pos.mean(axis=0)
    mrp = np.array([[np.mean(pos[:, a] < pos[:, b]) if a != b else np.nan for b in range(n)] for a in range(n)])
    out = {"n_units": n, "pairs": pairs, "comparable_pairs": n_comp, "incomparable_pairs": pairs - n_comp,
           "n_linear_extensions": len(exts),
           "dominance": [[names[a], names[b]] for a, b in zip(*np.where(dom))],
           "cover_relations": [[names[a], names[b]] for a, b in zip(*np.where(cover))],
           "equivalent_pairs": [[names[a], names[b]] for a, b in zip(*np.where(np.triu(equiv, 1)))]}
    ah = pd.DataFrame({"iso3": meta.iso3, "country": names, "average_height": avg_height,
                       "min_position": pos.min(axis=0), "max_position": pos.max(axis=0),
                       "n_dominates": dom.sum(axis=1), "n_dominated_by": dom.sum(axis=0),
                       "n_incomparable": (~comparable & ~np.eye(n, dtype=bool)).sum(axis=1)})
    mrp_df = pd.DataFrame(mrp, index=names, columns=names)
    return out, ah, mrp_df


def balance_table(meta, D):
    w = np.full(7, 1 / 7)
    R = (D - 1.0) / 4.0 * 60.0 + 70.0
    M = R.mean(axis=1)
    S = R.std(axis=1, ddof=0)
    ampi = M - S * (S / M)
    rows = []
    for j, r in meta.iterrows():
        lo = int(np.nanargmin(D[j])); hi = int(np.nanargmax(D[j]))
        tied = lambda v: " / ".join(DOMAINS[k] for k in range(7) if abs(D[j, k] - v) < 1e-9)   # list every tied domain
        rows.append({"iso3": r.iso3, "country": r.country,
                     "mean_domain_score": D[j].mean(), "rescaled_mean": M[j], "rescaled_sd": S[j],
                     "cv": S[j] / M[j], "penalty": S[j] * S[j] / M[j], "ampi": ampi[j],
                     "ampi_phase_scale": to_phase_scale(ampi[j], "AMPI"),
                     "geometric_mean": float(np.exp(np.log(D[j]).mean())),
                     "domain_range": D[j].max() - D[j].min(),
                     "lowest_domain": tied(D[j, lo]), "lowest_score": D[j, lo],
                     "highest_domain": tied(D[j, hi]), "highest_score": D[j, hi],
                     "rank_am": None, "rank_ampi": None})
    t = pd.DataFrame(rows)
    t["rank_am"] = ranks(t.mean_domain_score.to_numpy())
    t["rank_ampi"] = ranks(t.ampi.to_numpy())
    return t


def phase_rules(meta, D, published):
    am = D.mean(axis=1)
    gm = np.exp(np.log(D).mean(axis=1))
    bal = balance_table(meta, D)
    rows = []
    for j, r in meta.iterrows():
        rows.append({"iso3": r.iso3, "country": r.country, "year": r.year,
                     "mean_domain_score": am[j], "published_phase": published[j],
                     "ceiling_phase": math.ceil(round(am[j], 9)),
                     "nearest_phase": math.floor(am[j] + 0.5), "floor_phase": math.floor(am[j]),
                     "geometric_mean": gm[j], "geometric_ceiling_phase": math.ceil(round(gm[j], 9)),
                     "ampi_phase_scale": bal.ampi_phase_scale[j],
                     "ampi_ceiling_phase": math.ceil(round(bal.ampi_phase_scale[j], 9))})
    return pd.DataFrame(rows)


def run_all(path, label, rng, with_mc=True):
    meta, X = load_set(path)
    D = domain_scores(X, CORE, "available")
    published = np.array([math.ceil(round(v, 9)) for v in D.mean(axis=1)])
    res = {"meta": meta, "X": X, "D": D}
    res["domain_scores"] = pd.concat([meta, pd.DataFrame(D, columns=DOMAINS)], axis=1)
    res["phase_rules"] = phase_rules(meta, D, published)
    res["balance"] = balance_table(meta, D)
    res["poset"], res["avg_height"], res["mrp"] = partial_order(meta, D)
    if with_mc:
        res["rankdist"], res["sens"], res["mc_summary"] = uncertainty_analysis(meta, X, label, rng, published)
    return res


def save(res, prefix):
    res["domain_scores"].to_csv(OUT / f"{prefix}_domain_scores.csv", index=False)
    res["phase_rules"].to_csv(OUT / f"{prefix}_phase_rules.csv", index=False)
    res["balance"].to_csv(OUT / f"{prefix}_balance.csv", index=False)
    res["avg_height"].to_csv(OUT / f"{prefix}_poset_average_height.csv", index=False)
    res["mrp"].to_csv(OUT / f"{prefix}_poset_mrp.csv")
    (OUT / f"{prefix}_poset.json").write_text(json.dumps(res["poset"], indent=1, default=int))
    if "rankdist" in res:
        res["rankdist"].to_csv(OUT / f"{prefix}_rank_distribution.csv", index=False)
        res["sens"].to_csv(OUT / f"{prefix}_sobol.csv", index=False)
        (OUT / f"{prefix}_mc_summary.json").write_text(json.dumps(res["mc_summary"], indent=1))


def draw_weight_free(meta, poset, avg_height, mrp, path):
    """Draft figure for a partial order: A Hasse diagram, B mutual ranking probabilities, C average position."""
    import matplotlib.pyplot as plt
    n = len(meta)
    names = meta.country.tolist()
    iso = meta.iso3.tolist()
    dom = [(names.index(a), names.index(b)) for a, b in poset["dominance"]]
    cover = [(names.index(a), names.index(b)) for a, b in poset["cover_relations"]]

    depth = {}
    def get_depth(i):
        if i not in depth:
            above = [a for a, b in dom if b == i]
            depth[i] = 0 if not above else 1 + max(get_depth(a) for a in above)
        return depth[i]
    levels = {}
    for i in range(n):
        levels.setdefault(get_depth(i), []).append(i)
    xy = {}
    for lv, members in levels.items():
        for k, i in enumerate(sorted(members)):
            xy[i] = (k - (len(members) - 1) / 2, -lv)
    for c in range(n):                               # move a circle aside if a line would pass through it
        for a, b in cover:
            if c in (a, b):
                continue
            (x1, y1), (x2, y2) = xy[a], xy[b]
            if min(y1, y2) < xy[c][1] < max(y1, y2):
                x_on_line = x1 + (x2 - x1) * (xy[c][1] - y1) / (y2 - y1)
                if abs(x_on_line - xy[c][0]) < 0.35:
                    xy[c] = (xy[c][0] + 0.7, xy[c][1])

    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(18, 6), gridspec_kw={"width_ratios": [1.3, 1.1, 0.9]})
    for a, b in cover:
        axA.plot([xy[a][0], xy[b][0]], [xy[a][1], xy[b][1]], color="grey", lw=1.5, zorder=1)
    for i, (x, y) in xy.items():
        axA.scatter(x, y, s=1100, color="#e8f1ee", edgecolor="#2a7f62", zorder=2)
        axA.text(x, y, iso[i], ha="center", va="center", fontsize=8, zorder=3)
    axA.set_title("A. Hasse diagram (higher = ahead)")
    axA.margins(0.15)
    axA.axis("off")

    order = avg_height.sort_values("average_height").index.tolist()
    M = mrp.to_numpy()[np.ix_(order, order)]
    axB.imshow(M, cmap="Greens", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            if i != j:
                axB.text(j, i, f"{M[i, j] * 100:.0f}", ha="center", va="center", fontsize=6)
    axB.set_xticks(range(n)); axB.set_yticks(range(n))
    axB.set_xticklabels([iso[i] for i in order], rotation=90, fontsize=8)
    axB.set_yticklabels([iso[i] for i in order], fontsize=8)
    axB.set_title("B. % of orderings with row above column")

    axC.hlines(range(n), avg_height.loc[order, "min_position"], avg_height.loc[order, "max_position"], color="grey")
    axC.scatter(avg_height.loc[order, "average_height"], range(n), color="#2a7f62", zorder=3)
    axC.set_yticks(range(n)); axC.set_yticklabels([iso[i] for i in order])
    axC.invert_yaxis(); axC.set_xlim(0.5, n + 0.5)
    axC.set_xlabel("Position (1 = top)")
    axC.set_title("C. Average position and range")
    plt.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig
