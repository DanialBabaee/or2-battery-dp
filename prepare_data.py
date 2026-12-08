"""Step 1: raw Ember file -> cleaned hourly DE-LU 2024 series, descriptive statistics, price figure.

Usage:  python prepare_data.py data/raw/<ember_germany_hourly>.csv
"""
import sys, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data import load_prices, check_and_clean, describe, split_days

raw = Path(sys.argv[1])
s = load_prices(raw, year=2024)
s_h, report = check_and_clean(s)
stats = describe(s_h)
days = split_days(s_h)
stats["day_lengths"] = {str(k): v for k, v in
                        __import__("collections").Counter(len(v) for _, v in days).items()}
out = Path("data/processed"); out.mkdir(parents=True, exist_ok=True)
s_h.rename("price_eur_mwh").to_frame().to_csv(out / "de_lu_dayahead_2024_hourly.csv",
                                                index_label="datetime_local")
json.dump({"cleaning": report, "stats": stats}, open(out / "data_report.json", "w"), indent=2)
print(json.dumps({"cleaning": report, "stats": stats}, indent=2))

fig, ax = plt.subplots(2, 1, figsize=(9, 5.5))
ax[0].plot(s_h.index, s_h.values, lw=0.4, color="#2a6f97")
ax[0].set_ylabel("EUR/MWh"); ax[0].set_title("(a) Hourly day-ahead price, DE-LU, 2024", loc="left", fontsize=10)
prof = s_h.groupby(s_h.index.hour).agg(["mean", lambda x: x.quantile(.1), lambda x: x.quantile(.9)])
ax[1].fill_between(prof.index, prof.iloc[:, 1], prof.iloc[:, 2], color="#a9d6e5", label="10-90%")
ax[1].plot(prof.index, prof["mean"], color="#2a6f97", label="mean")
ax[1].set_xlabel("hour of day (local time)"); ax[1].set_title("(b) Average daily profile with 10th-90th percentile band", loc="left", fontsize=10); ax[1].set_xticks(range(0, 24, 3)); ax[1].set_ylabel("EUR/MWh"); ax[1].legend(frameon=False)
fig.tight_layout(); fig.savefig("results/fig_prices_2024.png", dpi=200)
