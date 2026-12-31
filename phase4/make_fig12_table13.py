"""Makes Figure 12 and Table 13 of the paper.

Reads the published result files of this repository and solves nothing:
    results/daily_results.csv, results/tables/table9, table10, table12
    data/processed/de_lu_dayahead_2024_hourly.csv
Writes, next to itself:
    fig12_gain_by_spread.png, table13_main_results.csv, fig12_table13.xlsx

Usage, from the repository root:  python phase4/make_fig12_table13.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
GROUPS = ["1 (narrowest)", "2", "3", "4", "5 (widest)"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, PLUM = "#257de0", "#a3246b"          # DP-NL as in Figures 3 to 11; option C

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300,
})


def gain_by_spread(root):
    """Annual realised profit by fifth of the days, sorted by daily price spread (max - min)."""
    price = pd.read_csv(root / "data/processed/de_lu_dayahead_2024_hourly.csv")
    by_day = price.groupby(price.datetime_local.str[:10]).price_eur_mwh
    spread = (by_day.max() - by_day.min()).rename("spread")
    daily = pd.read_csv(root / "results/daily_results.csv")
    profit = daily.pivot(index="day", columns="method", values="profit")
    active = daily.pivot(index="day", columns="method", values="hours_active")
    assert len(profit) == 366 and spread.index.equals(profit.index)

    # The daily file must add up to the published annual totals (Table 9).
    annual = pd.read_csv(root / "results/tables/table9_e2_main_comparison.csv").set_index("method").profit
    assert np.allclose(profit.sum()[annual.index], annual, atol=0.01)

    group = pd.qcut(spread, 5, labels=GROUPS).rename("group")
    t = profit.groupby(group, observed=True).sum()
    t = t[["DP-NL", "DP-NL-C", "MILP", "MILP-SEG"]].rename(
        columns={"DP-NL-C": "Option C", "MILP": "B2", "MILP-SEG": "B4"})
    t.insert(0, "days", group.value_counts().reindex(GROUPS))
    t.insert(1, "spread_min", spread.groupby(group, observed=True).min())
    t.insert(2, "spread_max", spread.groupby(group, observed=True).max())
    idle = (active == 0).groupby(group, observed=True).sum()
    t["B2 idle days"], t["DP-NL idle days"] = idle["MILP"], idle["DP-NL"]
    t["DP-NL minus B2"] = t["DP-NL"] - t["B2"]
    t["DP-NL minus B4"] = t["DP-NL"] - t["B4"]
    t["Option C minus B4"] = t["Option C"] - t["B4"]
    t["share of gain over B2 (%)"] = 100 * t["DP-NL minus B2"] / t["DP-NL minus B2"].sum()
    return t.reset_index()


def figure(t):
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 3.1), gridspec_kw={"width_ratios": [1, 1.45]})
    x = np.arange(5)
    label = [f"{a:.0f}–{b:.0f}" for a, b in zip(t.spread_min, t.spread_max)]

    def bars(axis, pos, values, width, color, name=None):
        axis.bar(pos, values, width=width, color=color, label=name)
        for p, v in zip(pos, values):
            text = f"{v:.0f}".replace("-", "−")
            axis.text(p, v + (14 if v >= 0 else -14), "0" if text == "−0" else text, ha="center",
                      va="bottom" if v >= 0 else "top", fontsize=7.5, color=INK)

    bars(ax[0], x, t["DP-NL minus B2"], 0.6, BLUE)
    ax[0].set_ylabel("Difference in realised profit (EUR)")
    ax[0].set_title("(a) DP-NL minus B2 linearised MILP", loc="left")
    bars(ax[1], x - 0.21, t["DP-NL minus B4"], 0.38, BLUE, "DP-NL (option A)")
    bars(ax[1], x + 0.21, t["Option C minus B4"], 0.38, PLUM, "option C")
    ax[1].set_title("(b) DP minus B4 segment MILP", loc="left")
    ax[1].legend(loc="upper right", ncol=2)
    for a in ax:
        a.set_ylim(-320, 800)
        a.axhline(0, color=INK2, lw=0.8)
        a.set_xticks(x, label)
        a.tick_params(axis="x", length=0, labelsize=7.5)
        a.grid(axis="x", visible=False)
        a.set_xlabel("Daily price spread (EUR/MWh)")
    fig.tight_layout()
    fig.savefig(OUT / "fig12_gain_by_spread.png", metadata={"Software": None})


def summary_table(root):
    """Base case and tested ranges of the main results (Tables 9, 10 and 12)."""
    e2 = pd.read_csv(root / "results/tables/table9_e2_main_comparison.csv").set_index("method")
    e3 = pd.read_csv(root / "results/tables/table10_e3_sensitivity.csv")
    e5 = pd.read_csv(root / "results/tables/table12_e5_baseline_calibration.csv")
    base = e3[e3.is_base].iloc[0]
    runs = e3[~e3.is_base]
    b2, b4 = e5[e5.planner == "B2"], e5[e5.planner == "B4"]
    rng = lambda s: (s.min(), s.max())
    rows = [
        ("RQ1", "Planning error of B2 (% of realised profit)", base.milp_gap_pct, *rng(runs.milp_gap_pct), *rng(b2.gap_pct_of_realised)),
        ("RQ1", "Planning error of B4 (% of realised profit)", base.segment_milp_gap_pct, *rng(runs.segment_milp_gap_pct), *rng(b4.gap_pct_of_realised)),
        ("RQ2", "Gain of DP-NL over B1 rule (%)", e2.loc["RULE", "dpnl_gain_pct"], *[np.nan] * 4),
        ("RQ2", "Gain of DP-NL over B2 linearised MILP (%)", base.dpnl_gain_pct, *rng(runs.dpnl_gain_pct), *rng(b2.dpnl_gain_pct)),
        ("RQ2", "Gain of DP-NL over B4 segment MILP (%)", base.dpnl_gain_vs_segment_pct, *rng(runs.dpnl_gain_vs_segment_pct), *rng(b4.dpnl_gain_pct)),
        ("Extension", "Gain of option C over B4 segment MILP (%)", base.option_c_gain_vs_segment_pct, *rng(runs.option_c_gain_vs_segment_pct), np.nan, np.nan),
    ]
    return pd.DataFrame(rows, columns=["question", "result", "base case", "E3 min", "E3 max", "E5 min", "E5 max"])


if __name__ == "__main__":
    root = OUT.parent
    groups, table = gain_by_spread(root), summary_table(root)
    figure(groups)
    table.to_csv(OUT / "table13_main_results.csv", index=False, lineterminator="\n")
    with pd.ExcelWriter(OUT / "fig12_table13.xlsx", engine="openpyxl") as xl:
        table.round(2).to_excel(xl, sheet_name="table13_main_results", index=False)
        groups.round(2).to_excel(xl, sheet_name="fig12_gain_by_spread", index=False)
        for sheet in xl.sheets.values():
            for col in sheet.columns:
                sheet.column_dimensions[col[0].column_letter].width = 2 + max(len(str(c.value or "")) for c in col)
            sheet.freeze_panes = "A2"
    print(groups.round(1).to_string()); print(table.round(1).to_string())
