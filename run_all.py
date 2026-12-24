"""Reproduce every number, table and figure of the paper with one command.

    python run_all.py            # full run (about 20 minutes on a laptop)
    python run_all.py --verify   # full run, then compare the results with results/manifest.json

Steps: unit tests -> data preparation (Table 4, Figure 2) -> E0 -> main run over all 366 days (E1, E2, E4)
-> E3 sensitivity -> E5 baseline calibration -> tables (CSV and Excel) -> figures -> manifest.

All methods are deterministic and E0 draws its 30 days with a fixed seed, so every output is identical
between runs except the solve-time columns, which depend on the computer. The manifest therefore stores a
SHA-256 hash of each result table with the time columns removed and values rounded to 6 decimals.
"""
import argparse
import hashlib
import json
import sys
import time
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pandas as pd

from src.data import prepare, split_days
from src import experiments as ex
from src import plots
from tests import test_core

RAW = Path("data/raw/ember_hourly_Germany.csv")
RES = Path("results")
TAB = RES / "tables"


def write(df, name, index=False):
    df.to_csv(TAB / f"{name}.csv", index=index, lineterminator="\n")
    return name


def rnd(v, nd=1):
    """Round half up on the decimal value (Python's format would print 143.25 as 143.2)."""
    q = Decimal(repr(round(float(v), 6))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    return f"{q:.{nd}f}"


def table4(report):
    st = report["stats"]
    rows = [
        ("Hours (days)", f"{st['hours']:,} ({st['days']}; 23 h on {st['short_days'][0]}, 25 h on {st['long_days'][0]})"),
        ("Missing / duplicate hours", f"{report['cleaning']['n_missing_hours']} / {report['cleaning']['n_duplicates']}"),
        ("Mean (standard deviation)", f"{rnd(st['mean'])} ({rnd(st['std'])})"),
        ("Median", rnd(st["median"])),
        ("Minimum / 5th percentile", f"{rnd(st['min'])} / {rnd(st['p05'], 2)}"),
        ("95th percentile / maximum", f"{rnd(st['p95'])} / {rnd(st['max'])}"),
        ("Hours with negative price (days affected)", f"{st['negative_hours']} ({st['negative_days']})"),
        ("Daily spread, max - min: mean / median", f"{rnd(st['mean_daily_spread'])} / {rnd(st['median_daily_spread'])}"),
        ("Daily spread: 10th-90th percentile / maximum",
         f"{rnd(st['p10_daily_spread'])}-{rnd(st['p90_daily_spread'])} / {rnd(st['max_daily_spread'])}"),
    ]
    return pd.DataFrame(rows, columns=["statistic", "value"])


def hourly_profile(s_local):
    """Average price by hour of day with the 10th-90th percentile band (Figure 2b, Section 3.6.4)."""
    g = s_local.groupby(s_local.index.hour)
    m = g.mean()
    df = pd.DataFrame({"hour": m.index, "mean": m.values,
                       "p10": g.quantile(0.10).values, "p90": g.quantile(0.90).values})
    v = df["mean"].values
    df["local_peak"] = [bool(0 < h < len(v) - 1 and v[h] > v[h - 1] and v[h] > v[h + 1]) for h in range(len(v))]
    df["local_trough"] = [bool(0 < h < len(v) - 1 and v[h] < v[h - 1] and v[h] < v[h + 1]) for h in range(len(v))]
    return df


def table_hash(path):
    df = pd.read_csv(path)
    df = df[[c for c in df.columns if "time" not in c.lower()]]
    num = df.select_dtypes("number").columns
    df[num] = df[num].round(6) + 0.0           # + 0.0 turns -0.0 into 0.0
    return hashlib.sha256(df.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def tied_optima_only(old, new, tol_eur=1.0, tol_pct=0.01):
    """True if two versions of Table 10 differ only in the realised results of B4, and by less than the tolerances.

    On a few days of the sensitivity runs the segment MILP has several optimal schedules with the same planned
    profit. Another HiGHS version may return another one of them, and its realised profit is slightly different.
    """
    if list(old.columns) != list(new.columns) or len(old) != len(new):
        return False
    for c in old.columns:
        if "time" in c.lower():
            continue
        if "segment" in c:
            if (old[c] - new[c]).abs().max() > (tol_pct if c.endswith("_pct") else tol_eur):
                return False
        elif c in old.select_dtypes("number").columns:
            if (old[c].round(6) != new[c].round(6)).any():
                return False
        elif (old[c].astype(str) != new[c].astype(str)).any():
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="compare the new results with results/manifest.json")
    a = ap.parse_args()
    t_start = time.perf_counter()
    old_manifest = json.loads((RES / "manifest.json").read_text()) if (RES / "manifest.json").exists() else None
    t10 = TAB / "table10_e3_sensitivity.csv"
    old_t10 = pd.read_csv(t10) if a.verify and t10.exists() else None
    TAB.mkdir(parents=True, exist_ok=True)

    print("[1/7] unit tests")
    for f in (test_core.test_rainflow_astm_example, test_core.test_transition_roundtrip,
              test_core.test_dp_plan_equals_simulation, test_core.test_optionA_full_cycle_matches_rainflow,
              test_core.test_dp_lin_matches_milp, test_core.test_optionB_transitions,
              test_core.test_segment_model_matches_rainflow, test_core.test_segment_milp,
              test_core.test_optionC_dominates_A, test_core.test_dp_matches_solver):
        f()
    print("      all passed")

    print("[2/7] data preparation (Table 4, Figure 2)")
    s, report = prepare(RAW)
    days = split_days(s)
    write(table4(report), "table4_price_statistics")

    print("[3/7] E0 validation")
    e0_days, e0 = ex.run_e0(days)
    e0_days.to_csv(RES / "e0_days.csv", index=False, lineterminator="\n")
    write(e0, "table6_e0_validation")
    solver_days, solver = ex.run_e0_solver(days)
    solver_days.to_csv(RES / "e0_solver_days.csv", index=False, lineterminator="\n")
    write(solver, "table6b_e0_solver_check")

    print("[4/7] main run over all days (E1, E2, E4)")
    daily, cycles, sched = ex.run_main(days)
    daily.to_csv(RES / "daily_results.csv", index=False, lineterminator="\n")
    cycles.to_csv(RES / "cycles.csv", index=False, lineterminator="\n")
    sched.to_csv(RES / "schedules.csv", index=False, lineterminator="\n")
    write(ex.e1_profit_gap(daily), "table7_e1_profit_gap")
    write(ex.e1_schedules(daily, sched, cycles), "table8_e1_schedule_metrics")
    write(ex.e2_summary(daily), "table9_e2_main_comparison")
    write(ex.e4_summary(daily), "table11_e4_state_options")
    write(ex.monthly(daily), "tableS1_monthly_profit", index=True)
    write(ex.efficiency_table(), "tableS2_model_efficiency")
    write(ex.model_constants(), "tableS3_model_constants")
    write(hourly_profile(s), "tableS4_hourly_price_profile")

    print("[5/7] E3 sensitivity and E5 baseline calibration")
    write(ex.run_e3(days), "table10_e3_sensitivity")
    write(ex.run_e5(days, daily), "table12_e5_baseline_calibration")

    print("[6/7] Excel workbook and figures")
    with pd.ExcelWriter(RES / "results.xlsx") as xw:
        for f in sorted(TAB.glob("*.csv")):
            pd.read_csv(f).to_excel(xw, sheet_name=f.stem[:31], index=False)
        e0_days.to_excel(xw, sheet_name="e0_days", index=False)
        solver_days.to_excel(xw, sheet_name="e0_solver_days", index=False)
        daily.to_excel(xw, sheet_name="daily_results", index=False)
        cycles.to_excel(xw, sheet_name="cycles", index=False)
        sched.to_excel(xw, sheet_name="schedules", index=False)
    day = plots.all_figures(RES, s)
    print(f"      sample day in Figure 3: {day}")

    print("[7/7] manifest")
    files = sorted(TAB.glob("*.csv")) + [RES / n for n in ("e0_days.csv", "e0_solver_days.csv", "daily_results.csv", "cycles.csv",
                                                             "schedules.csv")]
    manifest = {str(f.as_posix()): table_hash(f) for f in files}
    manifest["data/processed/de_lu_dayahead_2024_hourly.csv"] = hashlib.sha256(
        Path("data/processed/de_lu_dayahead_2024_hourly.csv").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    print(f"done in {time.perf_counter() - t_start:.0f} s")

    if a.verify:
        if old_manifest is None:
            sys.exit("no results/manifest.json to compare with")
        bad = [k for k, v in old_manifest.items() if manifest.get(k) != v]
        if bad == [t10.as_posix()] and old_t10 is not None and tied_optima_only(old_t10, pd.read_csv(t10)):
            print(f"verified: {len(old_manifest) - 1} of {len(old_manifest)} result files match the manifest; Table 10 "
                  "differs only in B4, within 1 EUR and 0.01 percentage points (tied MILP optima, see README)")
            return
        if bad:
            print("MISMATCH in:", *bad, sep="\n  ")
            sys.exit(1)
        print(f"verified: all {len(old_manifest)} result files match the manifest")
    else:
        (RES / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
