# Carry or dump? Replicating the zone-entry shot gap and testing how much survives adjustment

STA2112H (Statistical Learning I), University of Toronto, Fall 2026 · Group 10 · Graham Sayle and Alec Neme

**Start here:** the final report is `report/final_report.pdf` (source `report/final_report.qmd`). This README says how to regenerate every table and figure in it.

## Question and answer

Tulsky et al. (2013) found that carried zone entries produce about twice the shots of dump-ins. Among recorded entries in 13 Big Data Cup games, how much of that gap remains when carries and dumps are compared in the same game situation, and how strong would unmeasured confounding or unrecorded failed carries have to be to explain it away?

- Raw gap: 0.61 vs 0.25 shot attempts in the next 20 s, difference 0.36 [0.31, 0.41] (95% whole-game bootstrap).
- Adjusted: interacted regression 0.37 [0.31, 0.43]; double ML (AIPW, LightGBM) 0.35 [0.28, 0.43]. Recorded situation barely predicts the choice (AUC 0.60).
- Robustness value 0.21; break-even carry success rate 0.43 against 86–97% from event-data proxies.
- Expected goals: about 0.019 more per entry, from more shots rather than better ones.

## Setup

Python 3.10+ and `pip install -r requirements.txt` (numpy, pandas, scikit-learn, matplotlib, lightgbm, doubleml). On macOS, LightGBM also needs OpenMP (`brew install libomp`). The report is rendered with Quarto (`quarto render report/final_report.qmd --to typst`; Quarto bundles Typst, so no LaTeX is needed).

Tested versions. The saved outputs in `out/` were produced with Python 3.13.2, numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, LightGBM 4.7.0, DoubleML 0.11.4 and matplotlib 3.11.2 (macOS, Apple silicon); the report was rendered with Quarto 1.10.18. A rerun from a fresh clone with the newest packages on 2026-12-11 (pandas 3.1.2, scikit-learn 1.10.0, DoubleML 0.11.5) reproduced every shot-attempt output file byte for byte, apart from floating-point differences below 1e-13 in `out/subsets.csv`, and all 17 tests passed.

## Data

| Source | Where | In this repo? |
|---|---|---|
| Big Data Cup 2025 (3 games) and 2026 (10 games), Stathletes: event and shift files | <https://github.com/bigdatacup> | Yes, `data/raw/*Events.csv`, `data/raw/*Shifts.csv` (non-commercial research use). Tracking files are not used. |
| MoneyPuck.com NHL shot data, 2021–22 to 2025–26 (for the expected-goals model) | <https://moneypuck.com/data.htm> | No. Download the season files `shots_2021.zip` to `shots_2025.zip` into `data/raw/MoneyPuck/` (step 1 below); feature mapping in `docs/xg_covariates.md`. |

## How to run

From the repo root:

```
# 1. Expected-goals model (about 3 minutes). Download the five season files shots_2021.zip ...
#    shots_2025.zip from https://moneypuck.com/data.htm into data/raw/MoneyPuck/, then:
for Y in 2021 2022 2023 2024 2025; do
  python code/xg_features.py moneypuck data/raw/MoneyPuck/shots_$Y.zip out/xg_mp_$Y.csv
done
python -c "import pandas as pd; pd.concat([pd.read_csv(f'out/xg_mp_{y}.csv') for y in range(2021, 2026)]).to_csv('out/xg_mp_2021_2025.csv', index=False)"
python code/xg_features.py bdc data/raw out/xg_bdc_shots.csv
python code/xg_train.py out/xg_mp_2021_2025.csv out/xg_bdc_shots.csv out

# 2. Everything else (roughly 30–60 minutes on 2 cores). Without out/xg_bdc_predictions.csv the xG and
#    possession-context analyses are skipped and the shot-attempt results are still produced.
bash code/run_all.sh data/raw out

# 3. Tests, figures and report
python code/tests.py
python presentation/figs/make_figs.py
python presentation/figs/make_figs_additions.py
python report/make_figs.py
quarto render report/final_report.qmd --to typst
```

Random seeds are fixed in every script. The saved outputs behind the report (`out/`) are git-ignored and are included in the submitted reproducibility package. The xG numbers in the report come from Alec's run of step 1; a rerun on another machine gave slightly different xG values (for example a double ML gap of 0.0187 instead of 0.019) because two LightGBM settings for the xG model are nearly tied in validation. The shot-attempt results reproduce exactly.

## Where each result comes from

| Report item | Script | Output file(s) |
|---|---|---|
| Table 1, sample summary | `code/build_entries.py`, `code/analyze.py` | `out/entries.csv`, `out/balance.csv` |
| Table 3, main estimates and placebos | `code/analyze.py`, `code/analyze_final.py` | `out/results_table.csv`, `out/summary.json`, `out/summary_final.json` |
| Figure 1, overlap | `presentation/figs/make_figs.py` | `presentation/figs/fig_overlap.png` |
| Figure 2(a), sensitivity; Table 9, benchmarks | `code/analyze_final.py` (DoubleML `sensitivity_analysis`) | `out/sensitivity_grid.npz`, `out/sensitivity_benchmarks.csv`, `out/summary_final.json` |
| Figure 2(b) and Table 4, failed carries | `code/failed_carries.py`, `code/analyze_final.py` | `out/failed_carries.csv`, `out/summary_final.json` |
| Table 5, expected-goals outcome | `code/analyze_xg.py` | `out/xg_outcome_table.csv`, `out/xg_outcome_summary.json` |
| Table 6, robustness: windows | `code/windows_table.py` (via `run_all.sh`) | `out/window_sensitivity.csv`, `out/window_10/`, `out/window_30/` |
| Table 6, robustness: possession context | `code/analyze_extended.py` | `out/extended_table.csv`, `out/extended_summary.json` |
| Table 6, robustness: leave one game out | `code/analyze.py` | `out/leave_one_game_out.csv` |
| Table 6, robustness: fresh / tired legs | `code/subsets.py` | `out/subsets.csv` |
| Table 7, balance | `code/analyze.py` | `out/balance.csv` |
| Table 8 and Figure 3, xG model | `code/xg_train.py`, `presentation/figs/make_figs_additions.py` | `out/xg_metrics.csv`, `out/xg_model_settings.json`, `out/xg_bdc_predictions.csv` |
| Per-game gaps, DML tuning | `code/analyze.py`, `code/analyze_final.py` | `out/per_game.csv`, `out/dml_lgbm_tuning.csv` |

Figure 2 is drawn as two panels by `presentation/figs/make_figs.py` and joined by `report/make_figs.py`, which also copies the other figures into `report/figs/`.

## Code

| File | What it does |
|---|---|
| `code/build_entries.py` | Raw events + shifts → one row per carried or dumped entry: outcome, placebos, covariates (and xG outcome if predictions exist) |
| `code/wrangle.py` | Independent second entry builder and event cleaner (coordinates rotated to the attacking direction); base for the xG features |
| `code/tests.py` | Known-answer tests, plus a check that the two entry builders agree on every entry |
| `code/analyze.py` | Raw gap, cross-fitted propensity and trimming, interacted (Lin) regression, game bootstrap, leave-one-game-out, balance, placebos |
| `code/analyze_final.py` | Double ML (DoubleMLIRM, LightGBM, tuned once by grouped CV loss), sensitivity analysis and benchmarks, failed-carry break-even, bootstrap |
| `code/failed_carries.py` | Failed-carry proxies: defending takeaways (narrow) or takeaways/recoveries after an attacking possession (broad) 10–25 ft before the attacking blue line |
| `code/subsets.py` | Fresh-legs / tired-legs split at the median pre-entry shift time, with the `analyze.py` pipeline and game bootstrap |
| `code/windows_table.py` | Collects the 10, 20 and 30 s window results into one table |
| `code/xg_features.py`, `code/xg_train.py` | Shared xG features for MoneyPuck and Big Data Cup shots; logistic and LightGBM xG models, NHL test metrics, predictions for our shots |
| `code/analyze_xg.py` | The full pipeline with expected goals as the outcome |
| `code/analyze_extended.py` | Main vs extended (possession-context) covariates, for shots and xG |
| `code/run_all.sh` | Runs everything after the xG model, in order |

## Wrangling decisions

- **Outcome (`y`).** The entering team's shot attempts in the 20 s after the entry. That means `Shot` rows (on net, missed or blocked) plus `Goal` rows, which are a separate event in these files. The count stops at the next zone entry by either team, the next faceoff, or the end of the period, so a shot is never credited to two entries. Without the stop rule the means would be 0.72 vs 0.33.
- **Placebo (`y_pre`).** Shot attempts by either team in the 20 s before the entry, same period, no stop rule. This is the version used in the midway slides.
- **Event order.** About 4,900 events share a clock second, so both builders walk the raw file in row order rather than sorting by clock.
- **Teams.** The Cup anonymises teams per competition, so teams are prefixed with the season (`2025:Team D` and `2026:Team D` are different teams).
- **Covariates** (measured at or before the entry): seconds elapsed in the period, skater difference and an even-strength flag, score difference (clipped at ±2), |y| at the entry (distance from the middle of the ice), seconds since the last faceoff, mean seconds into the current shift for the entering team's skaters on the ice (median plus a missing flag when no shift matches), home, period (OT separate), and team.
- **Two independent builders agree.** `build_entries.py` (Graham) and `wrangle.py` (Alec) were written separately and give the same carry label, outcome, own-team placebo, time since faceoff and |y| for all 1,748 entries (`tests.py`).
- **Known data quirks:**
  - In periods 1–3 the raw x, y are absolute rink coordinates and teams switch ends each period. In overtime the raw file already records each event in the acting team's own attacking direction. This matters only for covariates that use signed x or y; `wrangle.py` handles it.
  - 16 entries have no player logged.
  - 5 dumped entries in the 2026 Team G @ Team L game are logged near centre ice (|x| < 20) rather than at the blue line. Check this before using entry location beyond |y|.
- **Balance note.** After inverse-probability weighting, the home/away imbalance gets larger (SMD −0.06 → 0.15; `out/balance.csv`). Home is adjusted for directly in the regression and double ML outcome models.

## References

Full references are in `report/references.bib` and the report. Main sources: Tulsky, Detweiler, Spencer & Sznajder (2013), MIT Sloan Sports Analytics Conference; Lin (2013); Chernozhukov et al. (2018); Chernozhukov, Cinelli, Newey, Sharma & Syrgkanis (2022), arXiv:2112.13398; Bach et al. (2022), DoubleML; Stathletes Big Data Cup; MoneyPuck.com.
