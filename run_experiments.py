"""Main comparison over all days (E1 linearisation error, E2 realised profit and solve time; optional E4 = option B).

Usage:  python run_experiments.py [--with-B] [--ds 0.01]
Output: results/daily_results.csv  (one row per day x method)
"""
import argparse, json
import numpy as np
import pandas as pd
from pathlib import Path
from src.config import DEFAULT as bp, GridParams
from src import evaluate as ev
from src.data import split_days, synthetic_prices

ap = argparse.ArgumentParser()
ap.add_argument("--with-B", action="store_true")
ap.add_argument("--ds", type=float, default=0.01)
ap.add_argument("--synthetic", action="store_true")
a = ap.parse_args()
gp = GridParams(ds=a.ds)

f = Path("data/processed/de_lu_dayahead_2024_hourly.csv")
if f.exists() and not a.synthetic:
    s = pd.read_csv(f, index_col=0)["price_eur_mwh"]
    s.index = pd.to_datetime(s.index, utc=True).tz_convert("Europe/Berlin")
    days = split_days(s)
else:
    days = synthetic_prices(30, seed=1)

rows = []
for d, lam in days:
    res = ev.run_day(lam, bp, gp, with_B=a.with_B)
    for m, r in res.items():
        rows.append(dict(day=str(d), hours=len(lam), method=m, planned=r["planned_obj"],
                         revenue=r["revenue"], deg_cost=r["deg_cost"], terminal=r["terminal"], profit=r["profit"],
                         efc=r["efc"], soc_end_dev=r["soc_end_dev"], curtailed=r["curtailed"], time=r["time"],
                         max_depth=max([c[0] for c in r["cycles"]], default=0.0)))
df = pd.DataFrame(rows)
Path("results").mkdir(exist_ok=True)
df.to_csv("results/daily_results.csv", index=False)
print(df.groupby("method")[["planned", "revenue", "deg_cost", "terminal", "profit", "efc", "time"]].sum().round(1))
