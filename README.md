# Data and code: robustness of Global Digital Health Monitor maturity phases in seven Eastern Mediterranean countries

This package reproduces every number, table and figure in the manuscript
"Digital health maturity phases and rankings in seven Eastern Mediterranean countries:
a methodological case study of robustness, balance and weight-free comparisons".

**Author:** Zhinya Kawa Othman (ORCID 0009-0008-3914-0867)

## Source data
Country records of the Global Digital Health Monitor (GDHM), https://digitalhealthmonitor.org/,
retrieved through the platform's public API on 26 October 2026 (2023–2024 records of the
22 WHO Eastern Mediterranean member states). Contact details of national focal points that
appear in the raw API responses are not included in this package.

## Contents
| Folder / file | What it holds |
|---|---|
| `emro-dht-data 26102026.xlsx` | The tidy dataset with a README sheet: records, item phases, analytic sets, domain scores, scoring-rule check, indicator dictionary |
| `data/` | The same data as CSV files. `analytic_primary.csv` = the 7 countries with government-approved records (31 item phases each); `analytic_sensitivity.csv` = with the 3 pending records added; `analytic_mar2023.csv` = Morocco 2023 record; `gdhm_emro_records.csv` = all 27 records; `gdhm_emro_long.csv` = item phases in long format; `scoring_rule_check.csv` = the 118 domain-level comparisons with the published scores |
| `code/` | `01_fetch_gdhm.py` downloads the raw records from the platform API (a new download reflects the platform on that day); `02_build_dataset.py` builds the tidy data from the raw responses and checks the published scoring rule; `03_data_workbook.py` built the Excel workbook (shown for transparency: it also reads an earlier workbook that is not included, so it does not run from this package); `04_make_figures.py` draws Figures 1–4 and Figures S1–S2 |
| `notebooks/` | The analysis, run in order: `step0_setup` … `step9_reporting`. `emro_tools.py` holds the scoring rules, Monte Carlo design, sensitivity estimators, balance index and partial order functions |
| `outputs/` | The analysis outputs (CSV and JSON) and, in `outputs/figures/`, the figures |
| `fonts/` | The Inter font used in the figures, with its licence (SIL Open Font License 1.1) |
| `maps/naturalearth_50m/` | Natural Earth 1:50m admin-0 country boundaries (public domain), used for all maps |

## How to reproduce
1. Python 3.13. Install the packages in `requirements.txt` (`pip install -r requirements.txt`).
2. Open the notebooks in `notebooks/` and run them in order from `step0_setup.ipynb` to `step8_sensitivity.ipynb`.
   They read the files in `data/` and `outputs/` and write to `outputs/`, including some draft plots (`draft_*.png`) that are not used in the manuscript.
   Then draw the figures with `python code/04_make_figures.py`, and run `step9_reporting.ipynb` last.
3. The Monte Carlo analysis (`step4_monte_carlo.ipynb`) uses a fixed random seed (`SEED = 20261026` in `emro_tools.py`),
   a base sample of 65,536 rows (458,752 model evaluations per scenario) and 1,000 bootstrap resamples, so it reproduces
   the published results (differences between computers are limited to the last decimal places of the stored numbers). Setting `emro_tools.WEIGHT_SCHEME = "dirichlet"` gives scenario C.

To rebuild the data from scratch, run `code/01_fetch_gdhm.py` and then `code/02_build_dataset.py`; the platform may
have changed since 26 October 2026, so a new download can differ from the data in this package.

## Where each table and figure comes from
| Manuscript item | File in `outputs/` |
|---|---|
| Table 1 | `primary_phase_rules.csv` |
| Table 2 | `primary_balance.csv` |
| Table 3 | `primary_poset_mrp.csv`, `primary_poset_average_height.csv` |
| Table S1 | `indicator_dictionary.csv` |
| Table S2 | `record_inventory.csv` |
| Table S3 | `scoring_choices.csv` |
| Table S4 | `primary_indicator_profile.csv` (phase counts); item phases in `data/analytic_primary.csv` |
| Table S5 | `primary_rank_distribution.csv` |
| Table S6 | `primary_sobol.csv` |
| Tables S7 and S8 | `domain_scores_analysed_records.csv` |
| Table S9 | `sensitivity_summary.csv`, with `sens_*` files for each scenario |
| Section 3.7 | `change_indicator.csv`, `change_domain.csv` |
| Figures 1–4, S1 and S2 | `figures/` |

## Key checks
- The reconstructed scoring rule reproduces the published overall phases of all 13 country-completed records on the current instrument (9 approved and 4 pending), and all 118 published domain scores and domain phases from 23 current-instrument records (`step1_check_data`).
- `outputs/key_numbers.json` and `outputs/results_traceability.csv` link each number in the manuscript to the output it comes from.

## License
MIT License (see `LICENSE`). The Inter font (`fonts/`) and the Natural Earth boundaries (`maps/`) keep their own terms.
