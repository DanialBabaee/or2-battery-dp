"""Evaluation protocol (Section 3.5): every schedule is replayed on the same nonlinear battery model and
judged by full rainflow degradation (ex post).

Realised profit (Eq. 14) = AC revenue - rainflow degradation cost + value of the end-of-day SOC deviation.
"""
import numpy as np

from .config import BatteryParams, DEFAULT, GridParams, DEFAULT_GRID
from . import battery as bat
from . import degradation as deg
from . import dp_solver as dps
from . import baselines as bl

METHODS = ("DP-NL", "DP-LIN", "MILP", "MILP-SEG", "RULE")


def evaluate_schedule(prices, p_ac_plan, bp: BatteryParams = DEFAULT):
    """Replay one daily AC schedule and compute the realised metrics."""
    lam = np.asarray(prices, dtype=float)
    p_plan = np.asarray(p_ac_plan, dtype=float)
    soc, p_real = bat.simulate_ac_schedule(p_plan, bp)
    revenue = float(np.sum(lam * p_real) * bp.dt)
    deg_cost, dmg, cycles = deg.rainflow_cost(soc, bp)
    terminal = float((soc[-1] - bp.s0) * bp.E_nom * lam.mean())   # value of SOC deviation at day end
    e_dis = float(np.sum(np.maximum(soc[:-1] - soc[1:], 0.0)) * bp.E_nom)   # internal discharge energy
    depth, count = deg.cycle_depths(soc)
    active = np.abs(p_real) > 1e-6
    return dict(revenue=revenue, deg_cost=deg_cost, damage=dmg, terminal=terminal,
                profit=revenue - deg_cost + terminal, soc=soc, p_ac=p_real,
                efc=e_dis / bp.E_nom,                                   # equivalent full cycles = discharge / E
                soc_end_dev=float(soc[-1] - bp.s0),
                curtailed=float(np.sum(np.abs(p_real - p_plan)) * bp.dt),   # curtailed energy [MWh]
                n_cycles=float(count.sum()),                            # rainflow cycles (half = 0.5)
                max_depth=float(depth.max()) if len(depth) else 0.0,
                mean_depth=float(np.sum(depth * count) / count.sum()) if len(depth) else 0.0,
                hours_active=int(active.sum()),
                hours_rated=int((np.abs(p_real) >= 0.95 * bp.P_max).sum()),
                cycle_depth=depth, cycle_count=count)


def solve(method, prices, bp: BatteryParams = DEFAULT, gp: GridParams = DEFAULT_GRID):
    """Plan one day with the named method. Returns the planner's output dictionary."""
    if method == "DP-NL":
        return dps.solve_day(prices, bp, gp, "nonlinear_A")
    if method == "DP-LIN":
        return dps.solve_day(prices, bp, gp, "linear")
    if method == "MILP":
        return bl.milp_linear(prices, bp)
    if method == "MILP-SEG":
        return bl.milp_segments(prices, bp)
    if method == "DP-EFF":                       # E5: nonlinear efficiency, linear degradation
        return dps.solve_day(prices, bp, gp, "nonlinear_efficiency_linear_degradation")
    if method == "DP-DEG":                       # E5: constant efficiency, option A degradation
        return dps.solve_day(prices, bp, gp, "linear_efficiency_option_A")
    if method == "RULE":
        return bl.rule_based(prices, bp)
    if method == "DP-NL-B":
        return dps.solve_day_optionB(prices, bp, gp)
    if method == "DP-NL-C":
        return dps.solve_day_optionC(prices, bp, gp)
    raise ValueError(method)


def run_day(prices, bp: BatteryParams = DEFAULT, gp: GridParams = DEFAULT_GRID, methods=METHODS):
    """Plan and evaluate one day with every method; returns {method: metrics}."""
    out = {}
    for m in methods:
        sol = solve(m, prices, bp, gp)
        ev = evaluate_schedule(prices, sol["p_ac"], bp)
        ev["planned_obj"] = sol.get("planned_obj", np.nan)
        ev["planned_rev"] = sol.get("planned_rev", np.nan)
        ev["planned_deg"] = sol.get("planned_deg", np.nan)
        ev["p_plan"] = np.asarray(sol["p_ac"], dtype=float)
        ev["time"] = sol["time"]
        out[m] = ev
    return out


def paired_test(daily_df, method_a="DP-NL", method_b="MILP", col="profit"):
    """Paired Wilcoxon signed-rank test on daily realised profit differences (a - b).

    Days with a zero difference are dropped before the test (Wilcoxon's original treatment).
    """
    from scipy.stats import wilcoxon
    piv = daily_df.pivot(index="day", columns="method", values=col)
    diff = (piv[method_a] - piv[method_b]).dropna()
    nz = diff[diff.abs() > 1e-9]
    stat, p = wilcoxon(nz) if len(nz) > 0 else (np.nan, np.nan)
    return dict(n_days=int(len(diff)), n_nonzero=int(len(nz)), mean_diff=float(diff.mean()),
                median_diff=float(diff.median()), share_a_better=float((diff > 1e-9).mean()),
                share_a_worse=float((diff < -1e-9).mean()), statistic=float(stat), p_value=float(p))
