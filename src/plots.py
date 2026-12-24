"""Figures of the paper (Figure 2 and Figures 3-11). Every figure is drawn from the files in results/.

Static PNG images at 300 dpi. Each method keeps one colour in every figure.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from .config import DEFAULT as BP

COLORS = {"DP-NL": "#257de0", "MILP": "#f47230", "DP-LIN": "#00b894", "MILP-SEG": "#7a4fd0", "RULE": "#c98a00", "DP-NL-B": "#d6578f"}
STYLE = {"DP-NL": dict(lw=2.2, marker="o", ms=2.5), "MILP": dict(lw=3.2), "DP-LIN": dict(lw=1.4, ls=(0, (4, 2))),
         "MILP-SEG": dict(lw=1.4, ls=(2, (2, 4))), "RULE": dict(lw=1.5), "DP-NL-B": dict(lw=1.5)}   # B3 and B4 dashes interleave on top of B2 where they coincide
LABELS = {"DP-NL": "DP-NL (this study)", "MILP": "B2 linearised MILP", "DP-LIN": "B3 DP-LIN", "MILP-SEG": "B4 segment MILP",
          "RULE": "B1 rule-based", "DP-NL-B": "DP-NL, option B"}
ORDER = ["DP-NL", "RULE", "MILP", "DP-LIN", "MILP-SEG"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 300, "figure.dpi": 100, "lines.linewidth": 1.6,
})
EUR = FuncFormatter(lambda v, _: f"{v:,.0f}")


def _save(fig, out, name):
    fig.tight_layout()
    fig.savefig(Path(out) / name, metadata={"Software": None})
    plt.close(fig)


def _title(ax, text):
    ax.set_title(text, loc="left")


# ---------------------------------------------------------------- Figure 2 (data section)
def fig_prices(s_local, out):
    fig, ax = plt.subplots(2, 1, figsize=(6.5, 4.6))
    w = s_local.tz_localize(None).resample("W-SUN")
    lo, hi, mean = w.min(), w.max(), w.mean()
    ax[0].fill_between(lo.index, lo.values, hi.values, color="#b6d5f8", lw=0, label="weekly min-max range")
    ax[0].plot(mean.index, mean.values, color="#1757ac", lw=1.6, label="weekly mean")
    ax[0].axhline(0, color=INK2, lw=0.6)
    ax[0].set_ylabel("Price (EUR/MWh)")
    ax[0].legend(loc="upper right", ncol=2)
    _title(ax[0], "(a) Weekly range and mean of the hourly day-ahead price, DE-LU, 2024")
    prof = s_local.groupby(s_local.index.hour)
    ax[1].fill_between(prof.mean().index, prof.quantile(0.1).values, prof.quantile(0.9).values,
                       color="#b6d5f8", lw=0, label="10th-90th percentile")
    ax[1].plot(prof.mean().index, prof.mean().values, color="#1757ac", marker="o", ms=3, label="mean")
    ax[1].axhline(0, color=INK2, lw=0.6)
    ax[1].set_xticks(range(0, 24, 3)); ax[1].set_xlim(0, 23)
    ax[1].set_xlabel("Hour of day (local time)"); ax[1].set_ylabel("Price (EUR/MWh)")
    ax[1].legend(loc="upper left", ncol=2)
    _title(ax[1], "(b) Average price by hour of day")
    _save(fig, out, "fig2_prices_2024.png")


# ---------------------------------------------------------------- Figure 3: sample day
def pick_sample_day(daily):
    """A typical trading day: among the 24-hour days on which all five methods trade, the day whose
    DP-NL minus MILP profit difference is closest to the median of those days."""
    d = daily[(daily.hours == 24) & daily.method.isin(ORDER)]
    active = d.pivot(index="day", columns="method", values="hours_active")
    days = active[(active[ORDER] > 0).all(axis=1)].index
    piv = d.pivot(index="day", columns="method", values="profit").loc[days]
    diff = piv["DP-NL"] - piv["MILP"]
    return (diff - diff.median()).abs().idxmin()


def fig_sample_day(schedules, day, out):
    x = schedules[schedules.day == day]
    price = x[x.method == "DP-NL"].sort_values("hour")
    fig, ax = plt.subplots(2, 1, figsize=(6.5, 4.6), sharex=True, gridspec_kw={"height_ratios": [1, 1.4]})
    ax[0].step(np.arange(len(price) + 1), np.r_[price.price.values, price.price.values[-1]], where="post", color=INK)
    ax[0].set_ylabel("Price (EUR/MWh)")
    _title(ax[0], f"(a) Day-ahead price on {day}")
    for m in ORDER:
        y = x[x.method == m].sort_values("hour")
        soc = np.r_[y.soc_start.values, y.soc_end.values[-1]] * 100
        ax[1].plot(np.arange(len(soc)), soc, color=COLORS[m], label=LABELS[m], **STYLE[m])
    ax[1].axhspan(BP.s_min * 100, BP.s_max * 100, color="#f5f5f5", zorder=0)
    ax[1].set_ylim(5, 95); ax[1].set_ylabel("State of charge (%)")
    ax[1].set_xlabel("Hour of day (local time)"); ax[1].set_xticks(range(0, 25, 3)); ax[1].set_xlim(0, 24)
    ax[1].legend(loc="lower left", ncol=2)
    _title(ax[1], "(b) Realised SOC path of each method")
    _save(fig, out, "fig3_sample_day.png")


# ---------------------------------------------------------------- Figure 6: annual results
def fig_annual(e2, out):
    t = e2.set_index("method").loc[ORDER]
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 3.1), gridspec_kw={"width_ratios": [1, 1.25]})
    y = np.arange(len(ORDER))[::-1]
    ax[0].barh(y, t.profit / 1000, color=[COLORS[m] for m in ORDER], height=0.55)
    for yi, m in zip(y, ORDER):
        v = t.loc[m, "profit"] / 1000
        ax[0].text(v + 0.4, yi, f"{v:.1f}", va="center", fontsize=8, color=INK)
    ax[0].set_yticks(y, [LABELS[m] for m in ORDER]); ax[0].set_xlim(0, t.profit.max() / 1000 * 1.18)
    ax[0].set_xlabel("Realised profit (thousand EUR)"); ax[0].grid(axis="y", visible=False)
    _title(ax[0], "(a) Realised profit, 2024")
    w = 0.36
    ax[1].barh(y + w / 2, t.revenue / 1000, height=w, color="#2370cd", label="market revenue")
    ax[1].barh(y - w / 2, t.deg_cost / 1000, height=w, color="#9dc8f7", label="rainflow degradation cost")
    ax[1].set_yticks(y, ["DP-NL", "B1", "B2", "B3", "B4"]); ax[1].grid(axis="y", visible=False)
    ax[1].set_xlim(0, t.revenue.max() / 1000 * 1.1); ax[1].set_ylim(-1.35, len(ORDER) - 0.5)
    ax[1].set_xlabel("Thousand EUR"); ax[1].legend(loc="lower center", ncol=2, fontsize=7.5)
    _title(ax[1], "(b) Revenue and degradation cost")
    _save(fig, out, "fig6_annual_results.png")


# ---------------------------------------------------------------- Figure 4: planned vs realised
def fig_planned_realised(daily, out):
    fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.75), sharex=True, sharey=True)
    v = daily[daily.method.isin(["MILP", "MILP-SEG", "DP-NL"])][["planned_obj", "profit"]]
    lim = [v.min().min() - 10, v.max().max() + 10]
    for a, m, tag in ((ax[0], "MILP", "(a)"), (ax[1], "MILP-SEG", "(b)"), (ax[2], "DP-NL", "(c)")):
        x = daily[daily.method == m]
        a.plot(lim, lim, color=INK2, lw=0.8, ls="--", label="planned = realised")
        a.scatter(x.planned_obj, x.profit, s=9, color=COLORS[m], alpha=0.65, lw=0, label="one day")
        a.text(0.04, 0.95, f"annual, thousand EUR:\nplanned {x.planned_obj.sum() / 1000:.1f}\nrealised {x.profit.sum() / 1000:.1f}",
               transform=a.transAxes, va="top", fontsize=7.5)
        a.set_xlim(lim); a.set_ylim(lim); a.set_aspect("equal")
        a.set_xlabel("Planned profit (EUR/day)")
        _title(a, f"{tag} {LABELS[m]}")
    ax[0].set_ylabel("Realised profit (EUR/day)")
    ax[2].legend(loc="lower right", fontsize=7)
    _save(fig, out, "fig4_planned_vs_realised.png")


# ---------------------------------------------------------------- Figure 5: operating behaviour
def fig_operation(cycles, schedules, out):
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.9))
    bins = np.linspace(0, 0.8, 9)
    centers = 100 * (bins[:-1] + bins[1:]) / 2
    w = 100 * (bins[1] - bins[0]) / (len(ORDER) + 1)
    for i, m in enumerate(ORDER):
        c = cycles[cycles.method == m]
        h, _ = np.histogram(c.depth.clip(upper=0.8 - 1e-9), bins=bins, weights=c["count"])
        ax[0].bar(centers + (i - (len(ORDER) - 1) / 2) * w, h, width=w * 0.9, color=COLORS[m], label=LABELS[m])
    ax[0].set_xlabel("Cycle depth (% of capacity)"); ax[0].set_ylabel("Rainflow cycles per year")
    ax[0].set_xticks(100 * bins[::2]); ax[0].grid(axis="x", visible=False)
    _title(ax[0], "(a) Cycle depth distribution")
    ax[0].legend(loc="upper right", fontsize=7)
    pb = np.linspace(0, 1, 11)
    pc = 100 * (pb[:-1] + pb[1:]) / 2
    w2 = 100 * (pb[1] - pb[0]) / (len(ORDER) + 1)
    act = schedules[schedules.p_real.abs() > 1e-6]
    for i, m in enumerate(ORDER):
        v = act[act.method == m].p_real.abs() / BP.P_max
        h, _ = np.histogram(v.clip(upper=1 - 1e-9), bins=pb)
        ax[1].bar(pc + (i - (len(ORDER) - 1) / 2) * w2, h, width=w2 * 0.9, color=COLORS[m])
    ax[1].set_xlabel("AC power (% of rated power)"); ax[1].set_ylabel("Active hours per year")
    ax[1].grid(axis="x", visible=False)
    _title(ax[1], "(b) Power level in active hours")
    _save(fig, out, "fig5_operation.png")


# ---------------------------------------------------------------- Figure 7: monthly
def fig_monthly(mon, out):
    fig, ax = plt.subplots(figsize=(6.5, 2.9))
    months = mon.index.values
    for m in ORDER:
        st = dict(STYLE[m]); st.setdefault("marker", "o"); st["ms"] = 3.5
        if m == "MILP-SEG":
            st["ls"] = "-"
        ax.plot(months, mon[m] / 1000, color=COLORS[m], label=LABELS[m], **st)
    ax.set_xticks(months, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_ylabel("Realised profit (thousand EUR)"); ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", ncol=2)
    _title(ax, "Realised profit by month, 2024")
    _save(fig, out, "fig7_monthly_profit.png")


# ---------------------------------------------------------------- Figure 8: sensitivity
def fig_sensitivity(e3, out):
    params = ["SOC grid step (%)", "k_p", "N_100", "R (EUR/kWh)", "kappa_u", "kappa_r"]
    names = {"SOC grid step (%)": "SOC grid step (%)", "k_p": "Stress exponent $k_p$",
             "N_100": "Cycle life $N_{100}$", "R (EUR/kWh)": "Replacement cost R (EUR/kWh)",
             "kappa_u": r"OCV slope $\kappa_u$", "kappa_r": r"Resistance rise $\kappa_r$"}
    fig, axs = plt.subplots(2, 3, figsize=(6.5, 4.5), sharey=True)
    for a, p in zip(axs.ravel(), params):
        x = e3[e3.parameter == p].sort_values("value_num")
        b = x[x.is_base]
        for col, c, lab, dy in (("dpnl_gain_pct", COLORS["MILP"], "gain over B2 (linearised MILP)", 6),
                                ("dpnl_gain_vs_segment_pct", COLORS["MILP-SEG"], "gain over B4 (segment MILP)", -13)):
            a.plot(x.value_num, x[col], color=c, marker="o", ms=4, label=lab)
            a.scatter(b.value_num, b[col], s=45, facecolor="white", edgecolor=c, zorder=3, lw=1.4)
            for xv, yv in zip(x.value_num, x[col]):
                if p == "N_100" and xv == 2000:          # 1908 and 2000 are too close to label both
                    continue
                a.annotate(f"{yv:.1f}", (xv, yv), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=7)
        ticks = [v for v in x.value_num if not (p == "N_100" and v == 2000)]
        a.set_xticks(ticks); a.set_xticklabels([f"{v:g}" for v in ticks])
        a.set_xlabel(names[p]); a.axhline(0, color=INK2, lw=0.6)
    for a in axs[:, 0]:
        a.set_ylabel("Gain of DP-NL (%)")
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))
    top = max(e3.dpnl_gain_pct.max() * 1.25, 1)
    axs[0, 0].set_ylim(min(0, e3.dpnl_gain_vs_segment_pct.min() * 1.3) - 3.0, top)
    fig.suptitle("Realised-profit gain of DP-NL over the two MILPs in the sensitivity runs (open circles: base case)",
                 x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(Path(out) / "fig8_sensitivity.png", metadata={"Software": None})
    plt.close(fig)


# ---------------------------------------------------------------- Figure 9: grid resolution
def fig_grid(e0s, e3, out):
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.7))
    ax[0].plot(e0s.grid_pct, e0s.rel_gap_pct, color=COLORS["DP-LIN"], marker="o", ms=4)
    for xv, yv in zip(e0s.grid_pct, e0s.rel_gap_pct):
        ax[0].annotate(f"{yv:.3f}%", (xv, yv), textcoords="offset points", xytext=(6, -11), fontsize=7)
    ax[0].set_xticks(e0s.grid_pct); ax[0].set_xlabel("SOC grid step (%)")
    ax[0].set_ylabel("Gap to MILP optimum (%)"); ax[0].set_ylim(0, e0s.rel_gap_pct.max() * 1.3)
    _title(ax[0], "(a) E0: DP-LIN against the MILP")
    g = e3[e3.parameter == "SOC grid step (%)"].sort_values("value_num")
    ax[1].plot(g.value_num, g.dpnl_mean_time_ms, color=COLORS["DP-NL"], marker="o", ms=4)
    for xv, yv in zip(g.value_num, g.dpnl_mean_time_ms):
        ax[1].annotate(f"{yv:.1f} ms", (xv, yv), textcoords="offset points", xytext=(6, 4), fontsize=7)
    ax[1].set_xticks(g.value_num); ax[1].set_xlabel("SOC grid step (%)")
    ax[1].set_ylabel("Mean solve time per day (ms)"); ax[1].set_ylim(0, g.dpnl_mean_time_ms.max() * 1.3)
    _title(ax[1], "(b) DP-NL solve time")
    _save(fig, out, "fig9_grid_resolution.png")


# ---------------------------------------------------------------- Figure 10: option A vs B
def fig_option_ab(daily, out):
    fig, ax = plt.subplots(figsize=(3.6, 3.3))
    mx = 0
    for m, lab in (("DP-NL", "option A (DP-NL)"), ("DP-NL-B", "option B")):
        x = daily[daily.method == m]
        ax.scatter(x.deg_cost, x.planned_deg, s=9, alpha=0.6, lw=0, color=COLORS[m], label=lab)
        mx = max(mx, x.deg_cost.max(), x.planned_deg.max())
    ax.plot([0, mx], [0, mx], color=INK2, ls="--", lw=0.8, label="planned = rainflow")
    ax.set_xlabel("Rainflow degradation cost (EUR/day)"); ax.set_ylabel("Planned degradation cost (EUR/day)")
    ax.set_aspect("equal"); ax.set_xlim(0, mx * 1.03); ax.set_ylim(0, mx * 1.03)
    ax.legend(loc="upper left")
    _title(ax, "E4: degradation cost seen by the DP")
    _save(fig, out, "fig10_option_A_vs_B.png")


# ---------------------------------------------------------------- Figure 11: baseline calibration
def fig_calibration(e5, out):
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 3.2), sharey=True)
    short = {"base: nameplate efficiency, reference depth 80%": "base (81.6%, depth 80%)",
             "reference depth 60%": "depth 60%", "reference depth 50%": "depth 50%", "reference depth 40%": "depth 40%",
             "round-trip efficiency 88.5%": "efficiency 88.5%",
             "round-trip efficiency 88.5%, reference depth 60%": "88.5%, depth 60%",
             "base: nameplate efficiency, 16 depth segments": "base (81.6%)"}
    x = e5[e5.planner.isin(["B2", "B4"])].reset_index(drop=True)
    y = np.arange(len(x))[::-1]
    col = [COLORS["MILP"] if p == "B2" else COLORS["MILP-SEG"] for p in x.planner]
    for a, v, nd in ((ax[0], x.gap_pct_of_realised, 1), (ax[1], x.dpnl_gain_pct, 1)):
        a.barh(y, v, color=col, height=0.6)
        for yi, vi in zip(y, v):
            a.annotate(f"{vi:.{nd}f}", (vi, yi), textcoords="offset points", xytext=(4 if vi >= 0 else -4, 0),
                       va="center", ha="left" if vi >= 0 else "right", fontsize=8)
        a.axvline(0, color=INK2, lw=0.8); a.grid(axis="y", visible=False)
    ax[0].set_yticks(y, [f"{p}: {short[s]}" for p, s in zip(x.planner, x.setting)])
    ax[0].set_xlim(-36, 36); ax[0].set_xlabel("Realised minus planned profit (% of realised)")
    ax[1].set_xlim(0, x.dpnl_gain_pct.max() * 1.18); ax[1].set_xlabel("Gain of DP-NL (%)")
    _title(ax[0], "(a) Error of the plan")
    _title(ax[1], "(b) Realised-profit gain of DP-NL")
    _save(fig, out, "fig11_baseline_calibration.png")


def all_figures(res_dir, s_local):
    res = Path(res_dir)
    out = res / "figures"
    out.mkdir(parents=True, exist_ok=True)
    daily = pd.read_csv(res / "daily_results.csv")
    cycles = pd.read_csv(res / "cycles.csv")
    sched = pd.read_csv(res / "schedules.csv")
    tabs = res / "tables"
    fig_prices(s_local, out)
    day = pick_sample_day(daily)
    fig_sample_day(sched, day, out)
    fig_annual(pd.read_csv(tabs / "table9_e2_main_comparison.csv"), out)
    fig_planned_realised(daily, out)
    fig_operation(cycles, sched, out)
    mon = pd.read_csv(tabs / "tableS1_monthly_profit.csv", index_col=0)
    fig_monthly(mon.loc[[str(m) for m in range(1, 13)]].set_index(pd.Index(range(1, 13))), out)
    e3 = pd.read_csv(tabs / "table10_e3_sensitivity.csv")
    fig_sensitivity(e3, out)
    fig_grid(pd.read_csv(tabs / "table6_e0_validation.csv"), e3, out)
    fig_option_ab(daily, out)
    fig_calibration(pd.read_csv(tabs / "table12_e5_baseline_calibration.csv"), out)
    return day
