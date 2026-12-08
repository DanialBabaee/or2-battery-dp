"""Evaluation protocol: every schedule is replayed on the same nonlinear battery model and judged by
full rainflow degradation (ex post). Realised profit = AC revenue - rainflow degradation cost + terminal SOC value.
"""
import numpy as np

from .config import BatteryParams, DEFAULT, GridParams, DEFAULT_GRID
from . import battery as bat
from . import degradation as deg
from . import dp_solver as dps
from . import baselines as bl

METHODS = ("DP-NL", "DP-LIN", "MILP", "RULE")


def evaluate_schedule(prices, p_ac_plan, bp: BatteryParams = DEFAULT):
    lam = np.asarray(prices, dtype=float)
    soc, p_real = bat.simulate_ac_schedule(p_ac_plan, bp)
    revenue = float(np.sum(lam * p_real) * bp.dt)
    deg_cost, dmg, cycles = deg.rainflow_cost(soc, bp)
    terminal = float((soc[-1] - bp.s0) * bp.E_nom * lam.mean())   # value of SOC deviation at day end
    e_dis = float(np.sum(np.maximum(soc[:-1] - soc[1:], 0.0)) * bp.E_nom)   # internal discharge energy
    return dict(revenue=revenue, deg_cost=deg_cost, damage=dmg, terminal=terminal,
                profit=revenue - deg_cost + terminal, soc=soc, p_ac=p_real,
                efc=e_dis / bp.E_nom, soc_end_dev=float(soc[-1] - bp.s0),
                curtailed=float(np.sum(np.abs(p_real - np.asarray(p_ac_plan)))),
                cycles=cycles)


def run_day(prices, bp: BatteryParams = DEFAULT, gp: GridParams = DEFAULT_GRID, methods=METHODS, with_B=False):
    out = {}
    for m in methods:
        if m == "DP-NL":
            sol = dps.solve_day(prices, bp, gp, "nonlinear_A")
        elif m == "DP-LIN":
            sol = dps.solve_day(prices, bp, gp, "linear")
        elif m == "MILP":
            sol = bl.milp_linear(prices, bp)
        elif m == "RULE":
            sol = bl.rule_based(prices, bp)
        elif m == "DP-NL-B":
            sol = dps.solve_day_optionB(prices, bp, gp)
        else:
            raise ValueError(m)
        ev = evaluate_schedule(prices, sol["p_ac"], bp)
        ev["planned_obj"] = sol.get("planned_obj", np.nan)
        ev["time"] = sol["time"]
        out[m] = ev
    if with_B and "DP-NL-B" not in methods:
        sol = dps.solve_day_optionB(prices, bp, gp)
        ev = evaluate_schedule(prices, sol["p_ac"], bp)
        ev["planned_obj"] = sol["planned_obj"]; ev["time"] = sol["time"]
        out["DP-NL-B"] = ev
    return out


def paired_test(daily_df, method_a="DP-NL", method_b="MILP", col="profit"):
    """Paired Wilcoxon signed-rank test on daily realised profit differences (a - b)."""
    from scipy.stats import wilcoxon
    piv = daily_df.pivot(index="day", columns="method", values=col)
    diff = (piv[method_a] - piv[method_b]).dropna()
    nz = diff[diff.abs() > 1e-9]
    stat, p = wilcoxon(nz) if len(nz) > 0 else (np.nan, np.nan)
    return dict(n_days=int(len(diff)), mean_diff=float(diff.mean()), share_a_better=float((diff > 1e-9).mean()),
                statistic=float(stat), p_value=float(p))
