"""Extended covariate set: does the carry-dump gap survive adjustment for possession context?

The main specification (analyze.py, analyze_final.py, analyze_xg.py) adjusts for period, time,
manpower, score, lane, time since faceoff, the entering team's shift time, home and team. This
script adds covariates built by build_entries.py, all measured before the carry/dump decision:

  poss_time       seconds from the start of the possession to the entry (rush vs settled)
  poss_start_x    where the possession started (attacking frame, feet)
  start_takeaway, start_recovery, start_faceoff    how it started
  n_passes        completed passes before the entry
  def_shift_time  defending team's mean time into the current shift (fatigue)

For each outcome (shot attempts y, expected goals y_xg) it runs the SAME pipeline twice, main
and extended specification: cross-fitted propensity, 0.05-0.95 trimming, interacted regression,
double ML (AIPW, LightGBM tuned by game-grouped CV), whole-game bootstrap (same draws as
analyze_final.py), and the Chernozhukov et al. (2022) sensitivity analysis with benchmarks.
The main-specification rows reproduce analyze_final.py / analyze_xg.py exactly.

Usage: python analyze_extended.py <entries_csv> <out_dir> [n_boot]
Outputs (in <out_dir>): extended_table.csv, extended_benchmarks.csv, extended_bootstrap.csv,
    extended_summary.json, fig_extended_estimates.png, fig_extended_overlap.png
"""
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import analyze
from analyze_final import BENCH_GROUPS, clean_cols, fit_dml, lgbm, pick_lgbm, trimmed_frame

warnings.filterwarnings("ignore")
BASE_NUM = list(analyze.NUM)
EXTRA = ["poss_time", "poss_start_x", "start_takeaway", "start_recovery", "start_faceoff",
         "n_passes", "def_shift_time"]
NEW_BENCH = {
    "Possession context (rush time, start type and place, passes)":
        ["poss_time", "poss_start_x", "start_takeaway", "start_recovery", "start_faceoff", "n_passes"],
    "Defending team's shift time": ["def_shift_time"],
}
OUTCOMES = {"y": "Shot attempts", "y_xg": "Expected goals"}


def use_spec(extended):
    """Point analyze.design() at the main or the extended covariate list."""
    analyze.NUM = BASE_NUM + (EXTRA if extended else [])


def smd(df, cols):
    """Standardized mean differences, carried minus dumped, unweighted."""
    d = df.carry.values == 1
    out = {}
    for c in cols:
        x = df[c].values.astype(float)
        sd = np.sqrt((x[d].var() + x[~d].var()) / 2) or 1.0
        out[c] = float((x[d].mean() - x[~d].mean()) / sd)
    return out


def run(df, outcome, extended, B):
    """Full pipeline for one outcome and one covariate set."""
    t0 = time.time()
    use_spec(extended)
    work = df.copy()
    work["y"] = work[outcome].astype(float)
    dt, point = trimmed_frame(work)
    X = clean_cols(analyze.design(dt))
    prm_m, prm_g, _ = pick_lgbm(X, dt.y.values, dt.carry.values, dt.orig_game.values)
    ml_m, ml_g = lgbm(prm_m, "clf"), lgbm(prm_g, "reg")
    fit = fit_dml(dt, ml_g, ml_m, seeds=range(10))
    theta = float(fit.coef[0])

    rng = np.random.default_rng(11)               # same draws as analyze_final.py
    games = work.orig_game.unique()
    boot = []
    for b in range(B):
        draw = rng.choice(games, size=len(games), replace=True)
        bdf = pd.concat([work[work.orig_game == g] for g in draw], ignore_index=True)
        try:
            bdt, bp = trimmed_frame(bdf, seed=b)
            bfit = fit_dml(bdt, ml_g, ml_m, seeds=(b,))
        except ValueError:
            continue
        boot.append(dict(lin_ate=bp["lin_ate"], dml_ate=float(bfit.coef[0]), n_trimmed=bp["n_trimmed"]))
    boot = pd.DataFrame(boot)
    ci = lambda c: [float(np.percentile(boot[c], 2.5)), float(np.percentile(boot[c], 97.5))]

    fit.sensitivity_analysis(cf_y=0.03, cf_d=0.03, rho=1.0)
    rv, rva = float(fit.sensitivity_params["rv"][0]), float(fit.sensitivity_params["rva"][0])
    groups = dict(BENCH_GROUPS, **(NEW_BENCH if extended else {}))
    bench = []
    for name, cols in groups.items():
        bm = fit.sensitivity_benchmark(benchmarking_set=cols)
        cf_y, cf_d = float(bm.loc["d", "cf_y"]), float(bm.loc["d", "cf_d"])
        row = dict(outcome=outcome, spec="extended" if extended else "main", benchmark=name,
                   cf_y=cf_y, cf_d=cf_d, rho=float(bm.loc["d", "rho"]),
                   delta_theta=float(bm.loc["d", "delta_theta"]))
        for k in (1, 3):
            fit.sensitivity_analysis(cf_y=min(k * cf_y, 0.99), cf_d=min(k * cf_d, 0.99), rho=1.0)
            row[f"lower_bound_{k}x"] = float(fit.sensitivity_params["theta"]["lower"][0])
        bench.append(row)

    e = point["e"]
    res = dict(outcome=outcome, spec="extended" if extended else "main",
               n_entries=len(work), n_trimmed=int(point["n_trimmed"]), n_kept=len(dt),
               propensity_auc=float(roc_auc_score(work.carry, e)),
               raw_trim=float(point["raw_trim"]),
               lin_ate=float(point["lin_ate"]), lin_ci=ci("lin_ate"),
               dml_ate=theta, dml_ci=ci("dml_ate"), dml_se_iid=float(fit.se[0]),
               mu_carry_trimmed=float(dt[dt.carry == 1].y.mean()),
               rv=rv, rva=rva, n_boot_ok=len(boot), lgbm_carry=prm_m, lgbm_outcome=prm_g,
               seconds=round(time.time() - t0))
    return res, bench, boot.assign(outcome=outcome, spec=res["spec"]), e


def main(entries_csv, out_dir, B=1000):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(entries_csv)
    missing = [c for c in EXTRA + ["y_xg"] if c not in df.columns]
    if missing:
        sys.exit(f"Missing columns {missing}: rebuild entries with build_entries.py ... <xg_predictions_csv>")
    df["orig_game"] = df["game"]

    jobs = [(o, ext) for o in OUTCOMES for ext in (False, True)]
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        futures = [pool.submit(run, df, o, ext, B) for o, ext in jobs]
        results = [f.result() for f in futures]
    rows = [r[0] for r in results]
    bench = pd.DataFrame([b for r in results for b in r[1]])
    boot = pd.concat([r[2] for r in results], ignore_index=True)
    e_ext = results[1][3]                       # extended-spec propensity (same for both outcomes)
    e_main = results[0][3]

    tbl = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, dict)} for r in rows])
    for c in ("lin_ci", "dml_ci"):
        tbl[[f"{c}_low", f"{c}_high"]] = pd.DataFrame(tbl.pop(c).tolist())
    tbl.to_csv(f"{out_dir}/extended_table.csv", index=False)
    bench.to_csv(f"{out_dir}/extended_benchmarks.csv", index=False)
    boot.to_csv(f"{out_dir}/extended_bootstrap.csv", index=False)
    means = df.groupby("carry")[EXTRA].mean()
    summary = dict(results=rows, covariate_means_by_carry={int(k): v for k, v in means.to_dict("index").items()},
                   covariate_smd=smd(df, EXTRA), extra_covariates=EXTRA)
    json.dump(summary, open(f"{out_dir}/extended_summary.json", "w"), indent=2, default=float)

    # ---------- figures ----------
    INK, MUTED, GRID_C = "#1f2328", "#6b7280", "#e5e7eb"
    C_MAIN, C_EXT = "#2a78d6", "#eb6834"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.6), dpi=200)
    for ax, (o, label) in zip(axes, OUTCOMES.items()):
        sub = {r["spec"]: r for r in rows if r["outcome"] == o}
        ticks = []
        for i, (est, name) in enumerate([("lin", "Interacted\nregression"), ("dml", "Double ML")]):
            for k, (spec, color) in enumerate([("main", C_MAIN), ("extended", C_EXT)]):
                r = sub[spec]
                yv = 1 - i + (0.15 if k == 0 else -0.15)
                lo, hi = r[f"{est}_ci"]
                ax.plot([lo, hi], [yv, yv], color=color, lw=2)
                ax.scatter([r[f"{est}_ate"]], [yv], color=color, s=24, zorder=3,
                           label=("Main covariates" if spec == "main" else "Extended covariates")
                           if i == 0 else None)
            ticks.append((1 - i, name))
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks([t[0] for t in ticks]); ax.set_yticklabels([t[1] for t in ticks])
        ax.set_ylim(-0.6, 1.6)
        ax.set_xlabel(f"Carried minus dumped ({label.lower()}, 20 s)")
        ax.set_title(label, loc="left", fontsize=9, color=INK)
        ax.grid(axis="x", color=GRID_C, lw=0.6); ax.set_axisbelow(True)
        for s_ in ("top", "right", "left"):
            ax.spines[s_].set_visible(False)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout(); fig.savefig(f"{out_dir}/fig_extended_estimates.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 2.9), dpi=200)
    bins = np.linspace(0, 1, 41)
    carry = df.carry.values == 1
    ax.hist(e_ext[carry], bins=bins, alpha=0.55, color="#2563eb", label=f"Carried (n={carry.sum()})")
    ax.hist(e_ext[~carry], bins=bins, alpha=0.55, color="#d97706", label=f"Dumped (n={(~carry).sum()})")
    for v in analyze.TRIM:
        ax.axvline(v, color=INK, lw=0.8, ls="--")
    n_tr = rows[1]["n_trimmed"]
    ax.set_title(f"Overlap, extended covariates: {n_tr} of {len(df)} entries trimmed "
                 f"(main: {rows[0]['n_trimmed']}); AUC {rows[1]['propensity_auc']:.2f} vs {rows[0]['propensity_auc']:.2f}",
                 fontsize=9, loc="left", color=INK)
    ax.set_xlabel("Estimated probability of carrying, e(X) (cross-fitted by game)")
    ax.set_ylabel("Entries")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", color=GRID_C, lw=0.6); ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{out_dir}/fig_extended_overlap.png"); plt.close(fig)

    show = tbl[["outcome", "spec", "n_trimmed", "propensity_auc", "lin_ate", "lin_ci_low", "lin_ci_high",
                "dml_ate", "dml_ci_low", "dml_ci_high", "rv", "rva"]]
    pd.set_option("display.width", 220)
    print(show.round(4).to_string(index=False))
    print(bench.round(4).to_string(index=False))
    print(json.dumps(summary["covariate_smd"], indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1000)
