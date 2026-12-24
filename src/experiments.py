"""Experiments E0-E5 (Table 3 of the paper).

E0  validation: DP-LIN (B3) against the MILP (B2) on the same linear model, three SOC grids, 30 random days;
    DP-NL against the solver HiGHS on the same nonlinear grid model, all days
E1  linearisation error (RQ1): planned versus realised profit of the linear planners; schedule differences
E2  main comparison (RQ2): realised profit and solution time of DP-NL against B1 to B4 over all days
E3  sensitivity: SOC grid, k_p, N_100, R, kappa_u, kappa_r (DP-NL against B2 and B4)
E4  state approximation: option A (DP-NL) against options B (augmented state) and C (daily SOC ceiling)
E5  baseline calibration: constant efficiency and reference depth of the linear planners, and one nonlinearity at a time

Every function returns pandas DataFrames; run_all.py writes them to results/.
"""
import time
import numpy as np
import pandas as pd

from .config import DEFAULT as BP, DEFAULT_GRID as GP, GridParams
from . import evaluate as ev
from . import dp_solver as dps
from . import baselines as bl

E0_SEED = 42
E0_N_DAYS = 30
MAIN_METHODS = ("DP-NL", "DP-LIN", "MILP", "MILP-SEG", "RULE", "DP-NL-B", "DP-NL-C")


# ---------------------------------------------------------------- E0
def e0_days(days):
    rng = np.random.default_rng(E0_SEED)
    return [days[i] for i in sorted(rng.choice(len(days), size=E0_N_DAYS, replace=False))]


def run_e0(days, grids=(0.02, 0.01, 0.005)):
    """Planned profit of DP-LIN and the MILP on the same linear model. Returns (per-day, summary)."""
    rows = []
    for ds in grids:
        gp = GridParams(ds=ds)
        for d, lam in e0_days(days):
            dp = dps.solve_day(lam, BP, gp, "linear")
            mi = bl.milp_linear(lam, BP)
            rows.append(dict(grid_pct=100 * ds, day=str(d), dp_lin=dp["planned_obj"], milp=mi["planned_obj"],
                             time_dp_s=dp["time"], time_milp_s=mi["time"]))
    df = pd.DataFrame(rows)
    summ = []
    for g, x in df.groupby("grid_pct", sort=False):
        summ.append(dict(grid_pct=g, n_days=len(x), dp_lin_total=x.dp_lin.sum(), milp_total=x.milp.sum(),
                         rel_gap_pct=100 * (x.milp.sum() - x.dp_lin.sum()) / abs(x.milp.sum()),
                         max_abs_gap=(x.milp - x.dp_lin).abs().max(),
                         dp_never_above_milp=bool((x.dp_lin <= x.milp + 1e-6).all()),
                         mean_time_dp_ms=1000 * x.time_dp_s.mean(), mean_time_milp_ms=1000 * x.time_milp_s.mean()))
    return df, pd.DataFrame(summ).sort_values("grid_pct").reset_index(drop=True)


def run_e0_solver(days):
    """DP-NL against HiGHS on the same grid model (Eq. 15), all days. Returns (per-day, one-row summary)."""
    rows = []
    for d, lam in days:
        a, b = dps.solve_day(lam, BP, GP, "nonlinear_A"), dps.solve_day_lp(lam, BP, GP, "nonlinear_A")
        rows.append(dict(day=str(d), dpnl_planned=a["planned_obj"], solver_planned=b["planned_obj"],
                         solver_integral=b["integral"], n_moves=b["n_moves"], time_dp_s=a["time"],
                         time_solver_s=b["time"]))
    x = pd.DataFrame(rows)
    gap = (x.dpnl_planned - x.solver_planned).abs()
    return x, pd.DataFrame([dict(n_days=len(x), moves_per_hour=int(x.n_moves.iloc[0]),
                                 dpnl_planned_total=x.dpnl_planned.sum(), solver_planned_total=x.solver_planned.sum(),
                                 max_abs_gap=gap.max(), days_equal=int((gap < 1e-6).sum()),
                                 solver_always_integral=bool(x.solver_integral.all()),
                                 mean_time_dp_ms=1000 * x.time_dp_s.mean(),
                                 mean_time_solver_ms=1000 * x.time_solver_s.mean())])


# ---------------------------------------------------------------- main run (E1, E2, E4)
def run_main(days, bp=BP, gp=GP, methods=MAIN_METHODS):
    """Plan and evaluate every day with every method.

    Returns (daily, cycles, schedules):
      daily      one row per day and method (planned and realised metrics, solve time)
      cycles     one row per rainflow cycle (depth, count) of each realised schedule
      schedules  one row per day, hour and method (price, planned and realised power, SOC at hour start)
    """
    d_rows, c_rows, s_rows = [], [], []
    for d, lam in days:
        res = ev.run_day(lam, bp, gp, methods)
        for m, r in res.items():
            d_rows.append(dict(day=str(d), hours=len(lam), method=m,
                               planned_obj=r["planned_obj"], planned_rev=r["planned_rev"],
                               planned_deg=r["planned_deg"], revenue=r["revenue"], deg_cost=r["deg_cost"],
                               terminal=r["terminal"], profit=r["profit"], efc=r["efc"],
                               n_cycles=r["n_cycles"], max_depth=r["max_depth"], mean_depth=r["mean_depth"],
                               hours_active=r["hours_active"], hours_rated=r["hours_rated"],
                               soc_end_dev=r["soc_end_dev"], curtailed_mwh=r["curtailed"], time_s=r["time"]))
            for dep, cnt in zip(r["cycle_depth"], r["cycle_count"]):
                c_rows.append(dict(day=str(d), method=m, depth=float(dep), count=float(cnt)))
            for h in range(len(lam)):
                s_rows.append(dict(day=str(d), hour=h, method=m, price=float(lam[h]),
                                   p_plan=float(r["p_plan"][h]), p_real=float(r["p_ac"][h]),
                                   soc_start=float(r["soc"][h]), soc_end=float(r["soc"][h + 1])))
    return pd.DataFrame(d_rows), pd.DataFrame(c_rows), pd.DataFrame(s_rows)


def e2_summary(daily):
    """Annual totals per method, improvement of DP-NL and paired Wilcoxon tests (E2, RQ2).

    Solve times exclude the one-off computation of the DP transition tables (see Table 10, table build time).
    """
    g = daily.groupby("method")
    tot = g[["revenue", "deg_cost", "terminal", "profit", "efc", "curtailed_mwh"]].sum()
    tot["mean_time_ms"] = 1000 * g["time_s"].mean()
    tot["max_time_ms"] = 1000 * g["time_s"].max()
    base = tot.loc["DP-NL", "profit"]
    tot["dpnl_gain_pct"] = 100 * (base - tot["profit"]) / tot["profit"].abs()
    tests = {b: ev.paired_test(daily, "DP-NL", b) for b in tot.index if b != "DP-NL"}
    for k in ("mean_diff", "median_diff", "share_a_better", "share_a_worse", "statistic", "p_value", "n_nonzero"):
        tot["wilcoxon_" + k] = [tests[m][k] if m in tests else np.nan for m in tot.index]
    order = [m for m in MAIN_METHODS if m in tot.index]
    return tot.loc[order].reset_index()


def e1_profit_gap(daily, methods=("MILP", "DP-LIN", "MILP-SEG", "DP-NL", "DP-NL-B", "DP-NL-C")):
    """Planned versus realised profit and its decomposition (E1, RQ1).

    realised - planned = (realised revenue - planned revenue) - (rainflow cost - planned cost) + terminal value
    """
    rows = []
    for m in methods:
        x = daily[daily.method == m]
        if x.empty:
            continue
        pl, re_ = x.planned_obj.sum(), x.profit.sum()
        rows.append(dict(method=m, planned_profit=pl, realised_profit=re_,
                         gap=re_ - pl, gap_pct_of_realised=100 * (re_ - pl) / abs(re_),
                         planned_revenue=x.planned_rev.sum(), realised_revenue=x.revenue.sum(),
                         revenue_effect=x.revenue.sum() - x.planned_rev.sum(),
                         planned_deg_cost=x.planned_deg.sum(), rainflow_deg_cost=x.deg_cost.sum(),
                         degradation_effect=-(x.deg_cost.sum() - x.planned_deg.sum()),
                         terminal_effect=x.terminal.sum(),
                         mean_abs_daily_gap=(x.profit - x.planned_obj).abs().mean(),
                         share_days_underestimated=float((x.profit > x.planned_obj + 1e-6).mean())))
    return pd.DataFrame(rows)


def e1_schedules(daily, schedules, cycles, ref="DP-NL"):
    """How the schedules differ (E1): operating metrics per method and SOC distance to DP-NL."""
    g = daily.groupby("method")
    out = pd.DataFrame({
        "efc_per_day": g.efc.mean(), "rainflow_cycles_per_day": g.n_cycles.mean(),
        "max_depth_mean": g.max_depth.mean(),
        "active_hours_per_day": g.hours_active.mean(), "rated_power_hours_per_day": g.hours_rated.mean(),
        "idle_days": g.apply(lambda x: int((x.hours_active == 0).sum()), include_groups=False),
        "curtailed_mwh_total": g.curtailed_mwh.sum(), "mean_abs_soc_end_dev": g.soc_end_dev.apply(lambda v: v.abs().mean()),
    })
    act = schedules[schedules.p_real.abs() > 1e-6]
    out["mean_abs_power_active_mw"] = act.groupby("method").p_real.apply(lambda v: v.abs().mean())
    rel = act.p_real.abs() / BP.P_max
    out["share_active_hours_20_50pct_power"] = ((rel >= 0.2) & (rel < 0.5)).groupby(act.method).mean()
    out["share_active_hours_above_70pct_power"] = (rel >= 0.7).groupby(act.method).mean()
    cw = cycles.assign(lo=(cycles.depth < 0.3) * cycles["count"], hi=(cycles.depth >= 0.7) * cycles["count"])
    cg = cw.groupby("method")
    out["rainflow_cycles_total"] = cg["count"].sum()
    # mean over the cycles of the year (half cycles weigh 0.5), so idle days do not pull it towards zero
    out["mean_cycle_depth"] = (cycles.depth * cycles["count"]).groupby(cycles.method).sum() / cg["count"].sum()
    out["share_cycles_depth_below_30pct"] = cg.lo.sum() / cg["count"].sum()
    out["share_cycles_depth_70pct_or_more"] = cg.hi.sum() / cg["count"].sum()
    act_d = daily.pivot(index="day", columns="method", values="hours_active")
    prof_d = daily.pivot(index="day", columns="method", values="profit")
    idle = {m: (act_d[m] == 0) & (act_d[ref] > 0) for m in act_d.columns}
    out["idle_days_while_dpnl_trades"] = {m: int(v.sum()) for m, v in idle.items()}
    out["dpnl_profit_on_those_days"] = {m: float(prof_d[ref][v].sum()) for m, v in idle.items()}
    piv = schedules.pivot_table(index=["day", "hour"], columns="method", values="soc_start")
    out["mean_abs_soc_diff_to_dpnl"] = {m: float((piv[m] - piv[ref]).abs().mean()) for m in piv.columns}
    pp = schedules.pivot_table(index=["day", "hour"], columns="method", values="p_real")
    sign = np.sign(pp.where(pp.abs() > 1e-6, 0.0))
    out["same_action_share_vs_dpnl"] = {m: float((sign[m] == sign[ref]).mean()) for m in pp.columns}
    order = [m for m in MAIN_METHODS if m in out.index]
    return out.loc[order].reset_index().rename(columns={"index": "method"})


def e4_summary(daily):
    """Option A (DP-NL) against options B and C: planned versus rainflow degradation, and the gain over B4 (E4)."""
    rows = []
    seg = daily.loc[daily.method == "MILP-SEG", "profit"].sum()
    for m, label in (("DP-NL", "A (state: SOC)"), ("DP-NL-B", "B (state: SOC, last turning point)"),
                     ("DP-NL-C", "C (state: SOC, daily ceiling search)")):
        x = daily[daily.method == m]
        vs = ev.paired_test(daily, m, "MILP-SEG")
        rows.append(dict(method=m, option=label, states=81 * 81 if m == "DP-NL-B" else 81,
                         gain_vs_segment_milp_pct=100 * (x.profit.sum() - seg) / abs(seg),
                         share_better_than_segment=vs["share_a_better"], share_worse_than_segment=vs["share_a_worse"],
                         wilcoxon_p_vs_segment=vs["p_value"],
                         planned_deg_cost=x.planned_deg.sum(), rainflow_deg_cost=x.deg_cost.sum(),
                         deg_error_pct=100 * (x.planned_deg.sum() - x.deg_cost.sum()) / x.deg_cost.sum(),
                         revenue=x.revenue.sum(), realised_profit=x.profit.sum(), efc=x.efc.sum(),
                         rainflow_cycles=x.n_cycles.sum(), mean_time_ms=1000 * x.time_s.mean()))
    return pd.DataFrame(rows)


def monthly(daily):
    """Realised profit by month and the gain of DP-NL over the two MILPs (B2, B4), plus the two half-years."""
    d = daily.copy()
    mo = pd.to_datetime(d.day).dt.month
    d["period"] = mo.astype(str)
    half = d.copy()
    half["period"] = np.where(mo.between(4, 9), "Apr-Sep", "Oct-Mar")
    tab = pd.concat([d, half]).pivot_table(index="period", columns="method", values="profit", aggfunc="sum")
    tab = tab.loc[[str(m) for m in range(1, 13)] + ["Apr-Sep", "Oct-Mar"]]
    tab["dpnl_gain_vs_milp_pct"] = 100 * (tab["DP-NL"] - tab["MILP"]) / tab["MILP"].abs()
    tab["dpnl_gain_vs_milp_eur"] = tab["DP-NL"] - tab["MILP"]
    tab["dpnl_gain_vs_segment_milp_pct"] = 100 * (tab["DP-NL"] - tab["MILP-SEG"]) / tab["MILP-SEG"].abs()
    tab["dpnl_gain_vs_segment_milp_eur"] = tab["DP-NL"] - tab["MILP-SEG"]
    return tab


def efficiency_table(bp=BP, powers=(0.03, 0.05, 0.1, 0.25, 0.4, 0.5, 0.75, 1.0), socs=(0.2, 0.5, 0.8)):
    """One-way and round-trip efficiency of the nonlinear model at constant AC power and SOC (Eqs. 3-5)."""
    from . import battery as bat
    rows = []
    for s in socs:
        for P in powers:
            p_int_d = float(bat.internal_from_dc(bat.dc_from_ac(np.array([P * bp.P_max]), bp), s, bp)[0])
            p_int_c = float(bat.internal_from_dc(bat.dc_from_ac(np.array([-P * bp.P_max]), bp), s, bp)[0])
            eta_d, eta_c = P * bp.P_max / p_int_d, -p_int_c / (P * bp.P_max)
            rows.append(dict(soc=s, power_share=P, eta_converter=float(bat.eta_pcs(np.array([P]), bp)[0]),
                             eta_charge=eta_c, eta_discharge=eta_d, round_trip=eta_c * eta_d))
    return pd.DataFrame(rows)


def e5_settings():
    """(planner group, label, method, BatteryParams used for planning); the evaluation always uses the base case.

    None of these settings changes the battery: they change only what the linear planners assume about it.
    """
    s = [("B2", "base: nameplate efficiency, reference depth 80%", "MILP", BP)]
    for d in (0.6, 0.5, 0.4):
        s.append(("B2", f"reference depth {100 * d:.0f}%", "MILP", BP.with_(lin_deg_ref_depth=d)))
    s.append(("B2", "round-trip efficiency 88.5%", "MILP", BP.with_(lin_round_trip=0.885)))
    s.append(("B2", "round-trip efficiency 88.5%, reference depth 60%", "MILP",
              BP.with_(lin_round_trip=0.885, lin_deg_ref_depth=0.6)))
    s.append(("B4", "base: nameplate efficiency, 16 depth segments", "MILP-SEG", BP))
    s.append(("B4", "round-trip efficiency 88.5%", "MILP-SEG", BP.with_(lin_round_trip=0.885)))
    s.append(("DP", "nonlinear efficiency, linear degradation", "DP-EFF", BP))
    s.append(("DP", "constant efficiency, option A degradation", "DP-DEG", BP))
    return s


def run_e5(days, daily):
    """How far the comparison depends on the calibration of the linear planners, and which nonlinearity pays (E5)."""
    from scipy.stats import wilcoxon
    ref = daily[daily.method == "DP-NL"].set_index("day").profit
    rows = []
    for group, label, method, bp_plan in e5_settings():
        prof, plan = [], 0.0
        for d, lam in days:
            sol = ev.solve(method, lam, bp_plan, GP)
            prof.append(ev.evaluate_schedule(lam, sol["p_ac"], BP)["profit"])
            plan += sol["planned_obj"]
        prof = pd.Series(prof, index=[str(d) for d, _ in days])
        diff = ref - prof
        nz = diff[diff.abs() > 1e-9]
        rows.append(dict(planner=group, setting=label, planned_profit=plan, realised_profit=prof.sum(),
                         gap_pct_of_realised=100 * (prof.sum() - plan) / abs(prof.sum()),
                         dpnl_gain_pct=100 * (ref.sum() - prof.sum()) / abs(prof.sum()),
                         share_dpnl_better=float((diff > 1e-9).mean()), share_dpnl_worse=float((diff < -1e-9).mean()),
                         wilcoxon_p_value=float(wilcoxon(nz)[1])))
    return pd.DataFrame(rows)


def model_constants(bp=BP):
    """Derived constants quoted in the Methodology section (Sections 3.2 and 3.4)."""
    from . import battery as bat
    from . import degradation as deg
    eta_c, eta_d = bat.lin_efficiencies(bp)
    x = np.linspace(0.01, 1.0, 991)
    eta = bat.eta_pcs(x, bp)
    dE = 0.4 * bp.E_nom                      # B1 block: 40% of capacity = 0.8 MWh of internal energy
    rows = [
        ("r0 on charge (1/MW)", bp.r_c0), ("r0 on discharge (1/MW)", bp.r_d0),
        ("nameplate eta_c (rated power, SOC 50%)", eta_c), ("nameplate eta_d (rated power, SOC 50%)", eta_d),
        ("nameplate round trip", eta_c * eta_d),
        ("converter efficiency peak at x (share of rated power)", float(x[np.argmax(eta)])),
        ("converter efficiency at its peak", float(eta.max())),
        ("delta_ref", 0.8),
        ("c_lin (EUR per MWh of internal discharge energy)", float(deg.linear_cost_per_mwh(bp))),
        ("cycles to end of life at 80% depth", 1.0 / float(deg.phi(0.8, bp))),
        ("N_100 of Xu et al. (2018b), 1 / 5.24e-4", 1.0 / 5.24e-4),
        ("2 Phi(0.5) / Phi(1)", float(2 * deg.phi(0.5, bp) / deg.phi(1.0, bp))),
        ("B1 charge power (MW)", dE / (2 * eta_c * bp.dt)), ("B1 discharge power (MW)", dE * eta_d / (2 * bp.dt)),
    ]
    return pd.DataFrame(rows, columns=["constant", "value"])


# ---------------------------------------------------------------- E3
def e3_settings():
    """(parameter, value label, BatteryParams, GridParams); base case first."""
    s = [("base", "base", BP, GP)]
    for ds in (0.005, 0.02):
        s.append(("SOC grid step (%)", f"{100 * ds:g}", BP, GridParams(ds=ds)))
    for kp in (1.0, 1.5):
        s.append(("k_p", f"{kp:g}", BP.with_(k_p=kp), GP))
    for n in (1908.0, 2000.0, 6000.0):       # 1908: stress coefficient 5.24e-4 of Xu et al. (2018b)
        s.append(("N_100", f"{n:g}", BP.with_(N_100=n), GP))
    for r in (150.0, 300.0):
        s.append(("R (EUR/kWh)", f"{r:g}", BP.with_(R_rep=1000.0 * r), GP))
    for ku in (0.0, 0.2):
        s.append(("kappa_u", f"{ku:g}", BP.with_(kappa_u=ku), GP))
    for kr in (0.0, 1.0):
        s.append(("kappa_r", f"{kr:g}", BP.with_(kappa_r=kr), GP))
    return s


BASE_VALUES = {"SOC grid step (%)": "1", "k_p": "2.03", "N_100": "3000", "R (EUR/kWh)": "200",
               "kappa_u": "0.1", "kappa_r": "0.5"}


def run_e3(days):
    """DP-NL against the MILPs B2 and B4 for every setting over all days (judged on that setting's nonlinear model)."""
    rows = []
    for param, val, bp, gp in e3_settings():
        dp_p = mi_p = mi_pl = dp_pl = sg_p = sg_pl = c_p = 0.0
        t_dp = []
        dps._TABLE_CACHE.clear()
        tb = time.perf_counter()
        dps.get_tables(bp, gp, "nonlinear_A")
        t_table = time.perf_counter() - tb
        t0 = time.perf_counter()
        for d, lam in days:
            r = ev.run_day(lam, bp, gp, ("DP-NL", "MILP", "MILP-SEG", "DP-NL-C"))
            dp_p += r["DP-NL"]["profit"]; mi_p += r["MILP"]["profit"]
            dp_pl += r["DP-NL"]["planned_obj"]; mi_pl += r["MILP"]["planned_obj"]
            sg_p += r["MILP-SEG"]["profit"]; sg_pl += r["MILP-SEG"]["planned_obj"]
            c_p += r["DP-NL-C"]["profit"]
            t_dp.append(r["DP-NL"]["time"])
        rows.append(dict(parameter=param, value=val, dpnl_profit=dp_p, milp_profit=mi_p,
                         segment_milp_profit=sg_p, dpnl_gain_pct=100 * (dp_p - mi_p) / abs(mi_p),
                         dpnl_gain_vs_segment_pct=100 * (dp_p - sg_p) / abs(sg_p),
                         milp_planned=mi_pl, milp_gap_pct=100 * (mi_p - mi_pl) / abs(mi_p),
                         option_c_profit=c_p, option_c_gain_vs_segment_pct=100 * (c_p - sg_p) / abs(sg_p),
                         option_c_gain_vs_milp_pct=100 * (c_p - mi_p) / abs(mi_p),
                         segment_milp_gap_pct=100 * (sg_p - sg_pl) / abs(sg_p), dpnl_planned=dp_pl, dpnl_gap_pct=100 * (dp_p - dp_pl) / abs(dp_p),
                         dpnl_mean_time_ms=1000 * float(np.mean(t_dp)), dpnl_table_build_time_ms=1000 * t_table,
                         wall_time_s=time.perf_counter() - t0))
    df = pd.DataFrame(rows)
    base = df.iloc[0]
    extra = []
    for p, v in BASE_VALUES.items():          # repeat the base case under each parameter for plotting
        b = base.copy(); b["parameter"] = p; b["value"] = v
        extra.append(b)
    df = pd.concat([df.iloc[1:], pd.DataFrame(extra)], ignore_index=True)
    df["is_base"] = [BASE_VALUES[p] == v for p, v in zip(df.parameter, df.value)]
    df["value_num"] = df.value.astype(float)
    return df.sort_values(["parameter", "value_num"]).reset_index(drop=True)
