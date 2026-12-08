"""E0 (validation): deterministic DP with the linearised model (DP-LIN) must reproduce the MILP optimum
up to the SOC-grid discretisation error. Uses the processed price file if present, else synthetic days.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from src.config import DEFAULT as bp, GridParams
from src import dp_solver as dps, baselines as bl
from src.data import split_days, synthetic_prices

f = Path("data/processed/de_lu_dayahead_2024_hourly.csv")
if f.exists():
    s = pd.read_csv(f, index_col=0)["price_eur_mwh"]
    s.index = pd.to_datetime(s.index, utc=True).tz_convert("Europe/Berlin")
    days = split_days(s)
    rng = np.random.default_rng(42)
    days = [days[i] for i in sorted(rng.choice(len(days), size=30, replace=False))]
    source = "DE-LU 2024 (30 random days)"
else:
    days = synthetic_prices(30, seed=1)
    source = "synthetic (30 days) -- replace after real data upload"

rows = []
for ds in (0.02, 0.01, 0.005):
    gp = GridParams(ds=ds)
    for d, lam in days:
        dp = dps.solve_day(lam, bp, gp, "linear")
        mi = bl.milp_linear(lam, bp)
        rows.append(dict(ds=ds, day=str(d), dp=dp["planned_obj"], milp=mi["planned_obj"],
                         t_dp=dp["time"], t_milp=mi["time"]))
df = pd.DataFrame(rows)
summ = df.groupby("ds").apply(lambda g: pd.Series(dict(
    dp_total=g.dp.sum(), milp_total=g.milp.sum(),
    rel_gap_pct=100 * (g.milp.sum() - g.dp.sum()) / abs(g.milp.sum()),
    max_abs_gap=(g.milp - g.dp).abs().max(), dp_never_above_milp=bool((g.dp <= g.milp + 1e-6).all()),
    mean_t_dp_ms=1000 * g.t_dp.mean(), mean_t_milp_ms=1000 * g.t_milp.mean())))
print("E0 source:", source); print(summ.to_string())
Path("results").mkdir(exist_ok=True)
df.to_csv("results/e0_days.csv", index=False)
summ.to_csv("results/e0_summary.csv")
json.dump({"source": source}, open("results/e0_meta.json", "w"))
