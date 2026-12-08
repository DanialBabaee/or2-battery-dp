# Deterministic DP for battery charge–discharge scheduling under known day-ahead prices

Code and data for the course project *Deterministic Dynamic Programming for Battery Charge–Discharge
Scheduling under Known Electricity Prices with Nonlinear Efficiency and Degradation*
(Operations Research 2, School of Industrial Engineering, University of Tehran).

A 1 MW / 2 MWh battery trades on the DE-LU day-ahead market in 2024 at hourly resolution. The main
method is deterministic dynamic programming (DP) with a nonlinear battery model: equivalent-circuit
losses, power-dependent converter efficiency and cycle-depth degradation. It is compared with a
rule-based strategy, a linearised MILP and DP with the linearised model. Every schedule is replayed on
the same nonlinear battery model, and its degradation cost is computed by full rainflow counting.

## Layout

Equation, table and figure numbers refer to the paper.

| Path | Content | In the paper |
| --- | --- | --- |
| `src/config.py` | All base-case parameters, with sources | Table 5 |
| `src/battery.py` | SOC balance, internal-resistance losses, converter efficiency, transitions, simulator | Eqs. (2)–(5) |
| `src/degradation.py` | Stress function, rainflow counting (ASTM E1049), option A cost, linear cost | Eqs. (6), (7), (10), (12) |
| `src/dp_solver.py` | Backward Bellman recursion (DP-NL, DP-LIN), option B (augmented state) | Eqs. (8), (9), (11) |
| `src/baselines.py` | B1 rule-based strategy, B2 MILP (HiGHS through SciPy) | Eq. (13) |
| `src/evaluate.py` | Replay on the nonlinear model, realised profit, paired Wilcoxon test | Eq. (14) |
| `src/data.py` | Loading and cleaning the Ember file, daily split, descriptive statistics | Data section, Table 4 |
| `prepare_data.py` | Raw file to `data/processed/`, statistics, price figure | Table 4, Figure 2 |
| `run_e0.py` | E0: DP-LIN against the MILP on 30 random days | Table 3 |
| `run_experiments.py` | E1 and E2 over all days, E4 with `--with-B` | Table 3 |
| `tests/test_core.py` | Unit tests: rainflow against the ASTM E1049 example, model round trip, DP consistency, option A against rainflow | |

## Reproduce

Python 3.13 and the exact package versions in `requirements.txt` were used.

```bash
pip install -r requirements.txt
python -m tests.test_core
python prepare_data.py data/raw/ember_hourly_Germany.csv
python run_e0.py
python run_experiments.py --with-B
```

All methods are deterministic, and the 30 E0 days are drawn with a fixed seed. Rerunning the
commands gives the same processed data, statistics and profits. Solve times depend on the hardware
and vary between runs. As a check, `run_e0.py` should report a relative gap between DP-LIN and the
MILP of 0.139% on the 1% SOC grid, with the DP never above the MILP optimum.

## Assumptions

Parameters taken from the literature are cited next to each value in `src/config.py`. Three groups
are assumptions of this study and are varied in the sensitivity analysis: the shape and size of the
SOC dependence of the internal resistance (`kappa_u`, `kappa_r`), the cycle life at full depth
(`N_100`) and the battery replacement cost (`R_rep`).

## Data

Hourly day-ahead prices for Germany (DE-LU bidding zone) from Ember, *European Wholesale Electricity
Price Data* (https://ember-energy.org/data/european-wholesale-electricity-price-data/), sourced from
the ENTSO-E Transparency Platform. Ember releases the data under CC BY 4.0, and the files in `data/`
are redistributed under the same licence with attribution to Ember. `data/raw/README.txt` records the
download date, coverage and SHA-256 checksum of the raw file. The code is MIT-licensed (`LICENSE`).

## Cite

See `CITATION.cff`. The Zenodo DOI is added there after the first release.
