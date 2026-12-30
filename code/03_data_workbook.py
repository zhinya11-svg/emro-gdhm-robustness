"""EMRO data workbook: every retrieved record, the analytic sets and the scoring rule check, with a README sheet."""
import json
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, Alignment

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data"
OUT = ROOT / "emro-dht-data 26102026.xlsx"
OLD = ROOT.parent / "EMRO_Digital_Health_Monitor_2023_2025.xlsx"
DOMS = ["Leadership and governance", "Strategy and investment", "Legislation, policy and compliance", "Workforce",
        "Standards and interoperability", "Infrastructure", "Services and applications"]

log = json.loads((D / "raw_api" / "extraction_log.json").read_text())
records = pd.read_csv(D / "gdhm_emro_records.csv", dtype={"year": str})
long = pd.read_csv(D / "gdhm_emro_long.csv", dtype={"indicator_code": str, "year": str})
current = long[long.year != "Version1"]
primary = pd.read_csv(D / "analytic_primary.csv", dtype={"year": str})
sens = pd.read_csv(D / "analytic_sensitivity.csv", dtype={"year": str})
check = pd.read_csv(D / "scoring_rule_check.csv", dtype={"year": str})

# Role of each record in the planned analysis
prim_keys = set(zip(primary.iso3, primary.year))
sens_keys = set(zip(sens.iso3, sens.year)) - prim_keys
multi = records[(records.status == "approved") & (records.year != "Version1")].groupby("iso3").year.nunique()
def role(r):
    if r.year == "Version1":
        return "Excluded: earlier instrument"
    if (r.iso3, r.year) in prim_keys:
        return "Primary analysis"
    if (r.iso3, r.year) in sens_keys:
        return "Sensitivity analysis"
    if r.status == "approved" and multi.get(r.iso3, 0) > 1:
        return "Change analysis"
    if r.status == "platform_prepopulated":
        return "Excluded: prepopulated by the platform"
    return "Excluded: superseded record"
records["analytic_role"] = records.apply(role, axis=1)
none = [i for i, v in log["countries"].items() if not v["published_years"]]
records = pd.concat([records, pd.DataFrame([{"iso3": i, "country": n, "year": "", "status": "no_record",
                                             "n_indicators": 0, "n_scored": 0, "analytic_role": "No record on the platform"}
                                            for i, n in zip(none, ["Djibouti", "Palestine", "Syrian Arab Republic"])])],
                    ignore_index=True)

# Domain scores (mean of scored core indicators) of every current record that has core scores in all 7 domains
core = current[current.indicator_code.str.isdigit()]
ds = core.groupby(["iso3", "country", "year", "status", "domain"]).phase.mean().round(4).unstack("domain")
ds = ds.dropna(subset=DOMS)[DOMS].reset_index()
ds["mean_domain_score"] = ds[DOMS].mean(axis=1).round(4)

# Comparison with the April 2026 domain-level workbook
old = pd.read_excel(OLD, sheet_name="1. Raw Data")
comp = []
for _, r in old.iterrows():
    sub = current[(current.iso3 == r["ISO Code"]) & (current.year == str(r["Year"]))].drop_duplicates("domain_id")
    for d, col in enumerate([c for c in old.columns if c.endswith("Score")], 1):
        new = sub[sub.domain_id == d].domain_score_published.iloc[0]
        comp.append({"iso3": r["ISO Code"], "year": r["Year"], "domain": DOMS[d - 1],
                     "score_april_workbook": r[col], "score_october_platform": new, "same": abs(new - r[col]) < 0.006})
comp = pd.DataFrame(comp)

# Item wording and phase descriptors as published on the platform for the current instrument
opts = json.loads((D / "raw_api" / "indicator_options.json").read_text(encoding="utf-8"))
dictionary = pd.DataFrame([{"domain_id": c["categoryId"], "domain": DOMS[c["categoryId"] - 1],
                            "indicator_code": i["indicatorCode"], "core_indicator": i["indicatorCode"].isdigit(),
                            "indicator_name": i["indicatorName"].strip(), "indicator_question": i["indicatorDefinition"].strip(),
                            **{f"phase_{s['score']}": s["scoreDefinition"].strip() for s in i["scores"] if s["score"] > 0}}
                           for c in opts for i in c["indicators"]])

sheets = {
    "Records": records,
    "Indicator phases": current,
    "Analytic primary": primary,
    "Analytic sensitivity": sens,
    "Domain scores": ds,
    "Scoring rule check": check,
    "Indicator dictionary": dictionary,
    "Update check": comp,
}
desc = [
    "Every GDHM record retrieved for the 22 EMRO member states, with status, items scored, published overall phase, the phase from the reconstructed rule and the planned analytic role",
    "Item-level phases (31 items, 7 domains) of every current-instrument record, blank = not scored. Version1 records are excluded",
    "Latest government-approved record per country, one column per item (7 countries)",
    "Primary set plus the latest submitted, pending-approval record of Afghanistan, Jordan and Yemen (10 countries)",
    "Domain scores (mean of the scored core indicators) of every current record with all 7 domains scored, and their mean",
    "Reconstruction of the published domain scores and phases from the item phases",
    "Wording of the 31 items, core or sub-indicator, and their phase 1 to 5 descriptors, from the platform (health_indicator_options)",
    "Domain scores of the 9 approved records in the April 2026 workbook compared with the October 2026 platform",
]
readme = ([("EMRO DHT data workbook", "", ""), ("Sheet", "Contents", "Rows")]
          + [(k, t, len(v)) for (k, v), t in zip(sheets.items(), desc)]
          + [("", "", ""),
             ("Source", f"Global Digital Health Monitor public API, retrieved {log['extracted_utc'][:10]}", log["api"]),
             ("Status codes", "approved = government approved; submitted_pending = submitted, awaiting government approval; "
                              "platform_prepopulated = filled by the platform from secondary sources; no_record = nothing published", ""),
             ("Scoring rule", "Domain score = mean of scored core (numbered) indicators; domain phase = score rounded up; "
                              "overall phase = mean of the 7 domain scores rounded up", ""),
             ("Scope", "Aggregated country-level records only. No individual-level or restricted data.", "")])

with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
    pd.DataFrame(readme).to_excel(xw, sheet_name="README", index=False, header=False)
    for k, v in sheets.items():
        v.to_excel(xw, sheet_name=k[:31], index=False)
wb = load_workbook(OUT)
for ws in wb.worksheets:
    for c in ws[1]:
        c.font = Font(bold=True)
    for col in ws.columns:
        ws.column_dimensions[col[0].column_letter].width = min(60, max(10, max(len(str(c.value or "")) for c in col[:200]) + 2))
ws = wb["README"]
for row in ws.iter_rows():
    for c in row:
        c.alignment = Alignment(wrap_text=True, vertical="top")
ws["A2"].font = ws["B2"].font = ws["C2"].font = Font(bold=True)
wb.save(OUT)
records.to_csv(D / "gdhm_emro_records_with_role.csv", index=False)
ds.to_csv(D / "domain_scores.csv", index=False)
print("written", OUT.name, {k: len(v) for k, v in sheets.items()})
print(records[["iso3", "year", "status", "analytic_role"]].to_string(index=False))
print("update check: same", int(comp.same.sum()), "of", len(comp))
