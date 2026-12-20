"""Price data: loading the Ember hourly wholesale day-ahead price file (sourced from ENTSO-E), cleaning,
splitting into local calendar days, and descriptive statistics.

Expected input: Ember 'European wholesale electricity price data', hourly file for Germany
(columns like 'Country', 'ISO3 Code', 'Datetime (UTC)', 'Datetime (Local)', 'Price (EUR/MWhe)').
Column names are matched loosely so that an ENTSO-E export also works.
"""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

TZ = "Europe/Berlin"


def _find_col(df, *keys):
    for c in df.columns:
        lc = c.lower()
        if all(k in lc for k in keys):
            return c
    return None


def load_prices(path, year=2024, country_hint=("germany", "deu", "de")):
    """Return a Series of hourly prices indexed by tz-aware local time (Europe/Berlin)."""
    df = pd.read_csv(path)
    ccol = _find_col(df, "country") or _find_col(df, "iso")
    if ccol is not None and df[ccol].nunique() > 1:
        mask = df[ccol].astype(str).str.lower().isin(country_hint)
        df = df[mask]
    pcol = _find_col(df, "price") or _find_col(df, "eur")
    ucol = _find_col(df, "utc")
    if ucol is not None:
        t = pd.to_datetime(df[ucol], utc=True)
    else:
        tcol = _find_col(df, "date") or _find_col(df, "time") or df.columns[0]
        t = pd.to_datetime(df[tcol], utc=True)
    s = pd.Series(df[pcol].astype(float).values, index=t.dt.tz_convert(TZ)).sort_index()
    s = s[s.index.year == year]
    return s


def check_and_clean(s: pd.Series):
    """Report gaps/duplicates; resample to an hourly grid in UTC, interpolate isolated gaps."""
    report = {}
    s_utc = s.tz_convert("UTC")
    report["n_raw"] = int(len(s_utc))
    report["n_duplicates"] = int(s_utc.index.duplicated().sum())
    s_utc = s_utc[~s_utc.index.duplicated(keep="first")]
    full = pd.date_range(s_utc.index.min().floor("h"), s_utc.index.max().floor("h"), freq="h", tz="UTC")
    step = pd.Series(s_utc.index).diff().dropna()
    report["median_step_min"] = float(step.median().total_seconds() / 60) if len(step) else np.nan
    s_h = s_utc.resample("h").mean().reindex(full)    # if sub-hourly, average to hourly
    report["n_missing_hours"] = int(s_h.isna().sum())
    s_h = s_h.interpolate(limit=3)
    report["n_missing_after_interp"] = int(s_h.isna().sum())
    report["n_negative"] = int((s_h < 0).sum())
    return s_h.tz_convert(TZ), report


def split_days(s_local: pd.Series):
    """List of (date, price array). DST days have 23 or 25 hours; DP and MILP accept any length."""
    days = []
    for d, grp in s_local.groupby(s_local.index.date):
        v = grp.values
        if np.isnan(v).any():
            continue
        days.append((d, v))
    return days


def describe(s_local: pd.Series):
    """Descriptive statistics reported in Table 4."""
    daily = s_local.groupby(s_local.index.date)
    spread = daily.max() - daily.min()
    neg_days = int((daily.min() < 0).sum())
    n_hours = daily.size()
    return {
        "hours": int(s_local.notna().sum()),
        "mean": float(s_local.mean()), "std": float(s_local.std()),
        "min": float(s_local.min()), "p05": float(s_local.quantile(0.05)),
        "median": float(s_local.median()), "p95": float(s_local.quantile(0.95)),
        "max": float(s_local.max()),
        "negative_hours": int((s_local < 0).sum()), "negative_days": neg_days,
        "mean_daily_spread": float(spread.mean()), "median_daily_spread": float(spread.median()),
        "p10_daily_spread": float(spread.quantile(0.10)), "p90_daily_spread": float(spread.quantile(0.90)),
        "max_daily_spread": float(spread.max()),
        "days": int(daily.ngroups),
        "short_days": [str(d) for d, n in n_hours.items() if n < 24],
        "long_days": [str(d) for d, n in n_hours.items() if n > 24],
    }


def prepare(raw_path, out_dir="data/processed", year=2024):
    """Raw Ember file -> cleaned hourly series (CSV) and data report (JSON). Returns (series, report)."""
    s = load_prices(raw_path, year=year)
    s_h, cleaning = check_and_clean(s)
    stats = describe(s_h)
    stats["day_lengths"] = {str(k): v for k, v in Counter(len(v) for _, v in split_days(s_h)).items()}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    s_h.rename("price_eur_mwh").to_frame().to_csv(out / f"de_lu_dayahead_{year}_hourly.csv",
                                                    index_label="datetime_local", lineterminator="\n")
    report = {"cleaning": cleaning, "stats": stats}
    with open(out / "data_report.json", "w") as f:
        json.dump(report, f, indent=2)
    return s_h, report


def load_processed(path="data/processed/de_lu_dayahead_2024_hourly.csv"):
    """Read the processed hourly series back with local time stamps."""
    s = pd.read_csv(path, index_col=0)["price_eur_mwh"]
    s.index = pd.to_datetime(s.index, utc=True).tz_convert(TZ)
    return s


def synthetic_prices(n_days=30, seed=0):
    """Synthetic day-ahead-like prices for code testing only (not used for results):
    morning and evening peaks, midday solar dip, occasional negative hours."""
    rng = np.random.default_rng(seed)
    h = np.arange(24)
    days = []
    for d in range(n_days):
        base = 80 + 15 * rng.standard_normal()
        shape = (25 * np.exp(-0.5 * ((h - 8) / 1.5) ** 2) + 45 * np.exp(-0.5 * ((h - 19) / 2.0) ** 2)
                 - (40 + 30 * rng.random()) * np.exp(-0.5 * ((h - 13) / 2.2) ** 2) - 15 * (h < 5))
        p = base + shape + 8 * rng.standard_normal(24)
        days.append((d, p))
    return days
