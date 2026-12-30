"""Download Global Digital Health Monitor (GDHM) records for the 22 WHO EMRO member states.

Saves the unmodified API responses (indicator-level phases for every published
year and the per-year submission summary) to data/raw_api/, together with an
extraction log. Nothing is transformed here; 02_build_dataset.py does that.
"""
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw_api"
RAW.mkdir(parents=True, exist_ok=True)

API = "https://monitor.digitalhealthmonitor.org/api"
EMRO = ["AFG", "BHR", "DJI", "EGY", "IRN", "IRQ", "JOR", "KWT", "LBN", "LBY", "MAR", "OMN", "PAK", "PSE", "QAT", "SAU", "SOM", "SDN", "SYR", "TUN", "ARE", "YEM"]


def get(path):
    with urllib.request.urlopen(f"{API}/{path}", timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


log = {"extracted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
       "api": API, "countries": {}}
for iso in EMRO:
    years = get(f"countries/{iso}/published_years")
    yoy = get(f"countries/{iso}/year_on_year")
    (RAW / f"{iso}_year_on_year.json").write_text(json.dumps(yoy, ensure_ascii=False, indent=1), encoding="utf-8")
    summaries = {}
    for y in years:
        summaries[y] = get(f"countries/{iso}/country_summary?year={y}")
        time.sleep(0.3)
    (RAW / f"{iso}_summaries.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=1), encoding="utf-8")
    log["countries"][iso] = {"published_years": years}
    time.sleep(0.3)

# Item wording and phase descriptors of the current instrument
(RAW / "indicator_options.json").write_text(json.dumps(get("health_indicator_options"), ensure_ascii=False, indent=1),
                                            encoding="utf-8")

(RAW / "extraction_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
print(json.dumps(log, indent=1))
