"""Build the tidy indicator-level EMRO dataset from the raw GDHM API responses.

Outputs (data/):
  gdhm_emro_long.csv        one row per country, year and indicator (all published records)
  gdhm_emro_records.csv     one row per country-year with submission status and coverage
  analytic_primary.csv       latest government-approved record per country (wide, 31 indicators)
  analytic_sensitivity.csv   primary set plus the latest submitted, pending-approval record of every
                             country without an approved record
  scoring_rule_check.csv     reconstruction of the published domain and overall phases
"""
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw_api"
OUT = ROOT / "data"

DOMAINS = {1: "Leadership and governance", 2: "Strategy and investment",
           3: "Legislation, policy and compliance", 4: "Workforce",
           5: "Standards and interoperability", 6: "Infrastructure",
           7: "Services and applications"}
EMRO = ["AFG", "BHR", "DJI", "EGY", "IRN", "IRQ", "JOR", "KWT", "LBN", "LBY", "MAR", "OMN", "PAK", "PSE", "QAT", "SAU", "SOM", "SDN", "SYR", "TUN", "ARE", "YEM"]
PREPOP = "prepopulateddata@nocountrycontact.com"

rows, recs = [], []
for iso in EMRO:
    if not (RAW / f"{iso}_year_on_year.json").exists():
        continue
    yoy = json.loads((RAW / f"{iso}_year_on_year.json").read_text(encoding="utf-8"))
    summ = json.loads((RAW / f"{iso}_summaries.json").read_text(encoding="utf-8"))
    for y in yoy["yearOnYearData"]:
        c = y["data"]["country"]
        cats = c.get("categories") or []
        if not cats:
            continue
        s = summ.get(y["year"], {})
        approved = bool(s.get("govtApproved"))
        feeder = s.get("dataFeederEmail", "")
        status = ("approved" if approved else
                  "platform_prepopulated" if feeder == PREPOP else "submitted_pending")
        n_scored = 0
        for cat in cats:
            for ind in cat.get("indicators") or []:
                ph = ind.get("score")
                ph = None if ph in (-1, None) else int(ph)
                n_scored += ph is not None
                rows.append({"iso3": iso, "country": c["countryName"], "year": y["year"],
                             "status": status, "domain_id": cat["id"], "domain": DOMAINS[cat["id"]],
                             "indicator_id": ind["id"], "indicator_code": ind["code"],
                             "indicator_name": ind["name"].strip(), "phase": ph,
                             "domain_score_published": None if cat.get("overallScore") in (-1, None) else cat["overallScore"],
                             "domain_phase_published": None if cat.get("phase") in (-1, None) else cat["phase"]})
        dom_scores = [cat.get("overallScore") for cat in cats if cat.get("overallScore") not in (-1, None)]
        recs.append({"iso3": iso, "country": c["countryName"], "year": y["year"], "status": status,
                     "n_indicators": sum(len(cat.get("indicators") or []) for cat in cats),
                     "n_scored": n_scored, "updated": c.get("updatedDate"),
                     "overall_phase_published": None if c.get("countryPhase") in (-1, None) else c.get("countryPhase"),
                     "overall_phase_ceiling_rule": (math.ceil(round(sum(dom_scores) / len(dom_scores), 6))
                                                    if len(dom_scores) == 7 else None)})

long = pd.DataFrame(rows)
long.to_csv(OUT / "gdhm_emro_long.csv", index=False)
records = pd.DataFrame(recs)
records.to_csv(OUT / "gdhm_emro_records.csv", index=False)

# Instrument version check: 'Version1' records predate the current 31-item framework
current = long[long.year != "Version1"].copy()
current["year_num"] = current.year.astype(int)

# Scoring rule reconstruction: domain score = mean of the scored core indicators in the domain (numeric codes),
# domain phase = ceiling of the domain score, overall phase = ceiling of the mean domain score.
# The mean of all items, sub-indicators included, is kept for comparison and does not reproduce the published scores.
chk = []
current["is_core"] = current.indicator_code.astype(str).str.isdigit()
for (iso, yr, st), g in current.groupby(["iso3", "year", "status"]):
    dom = g.groupby("domain_id").agg(mean_all_items=("phase", "mean"),
                                     pub_score=("domain_score_published", "first"),
                                     pub_phase=("domain_phase_published", "first"))
    dom["mean_core"] = g[g.is_core].groupby("domain_id").phase.mean()
    for d, r in dom.iterrows():
        if pd.isna(r.pub_score):
            continue
        chk.append({"iso3": iso, "year": yr, "status": st, "domain_id": d,
                    "mean_core_indicators": round(r.mean_core, 4), "mean_all_items": round(r.mean_all_items, 4),
                    "published_score": r.pub_score,
                    "score_match_core": abs(r.mean_core - r.pub_score) < 0.006,
                    "score_match_all_items": abs(r.mean_all_items - r.pub_score) < 0.006,
                    "ceiling_phase": math.ceil(round(r.mean_core, 6)), "published_phase": r.pub_phase,
                    "phase_match": math.ceil(round(r.mean_core, 6)) == r.pub_phase})
chk = pd.DataFrame(chk)
chk.to_csv(OUT / "scoring_rule_check.csv", index=False)

# Analytic sets (current framework only)
wide_cols = ["iso3", "country", "year", "status"]
def wide(sel):
    w = sel.pivot_table(index=wide_cols, columns="indicator_code", values="phase", aggfunc="first")
    order = (current[["indicator_id", "indicator_code"]].drop_duplicates()
             .sort_values("indicator_id").indicator_code.tolist())
    return w[[c for c in order if c in w.columns]].reset_index()

appr = current[current.status == "approved"]
latest_appr = appr.loc[appr.groupby("iso3").year_num.transform("max") == appr.year_num]
primary = wide(latest_appr)
primary.to_csv(OUT / "analytic_primary.csv", index=False)

pend = current[(current.status == "submitted_pending") & ~current.iso3.isin(appr.iso3.unique())]
latest_pend = pend.loc[pend.groupby("iso3").year_num.transform("max") == pend.year_num]
sens = wide(pd.concat([latest_appr, latest_pend]))
sens.to_csv(OUT / "analytic_sensitivity.csv", index=False)

print(records.to_string(index=False))
ov = records[records.year != "Version1"].dropna(subset=["overall_phase_published", "overall_phase_ceiling_rule"])
print("overall phase reproduced", int((ov.overall_phase_published == ov.overall_phase_ceiling_rule).sum()), "of", len(ov))
print("\nscoring rule: domain score reproduced from core indicators", int(chk.score_match_core.sum()), "of", len(chk),
      "| from all items", int(chk.score_match_all_items.sum()), "of", len(chk),
      "| ceiling phase reproduced", int(chk.phase_match.sum()), "of", len(chk))
print("\nprimary set:\n", primary[wide_cols].to_string(index=False))
print("\nsensitivity set:\n", sens[wide_cols].to_string(index=False))
