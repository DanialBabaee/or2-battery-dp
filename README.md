# *Deterministic Dynamic Programming for Battery Charge–Discharge Scheduling under Known Electricity Prices with Nonlinear Efficiency and Degradation*

University of Tehran | College of Engineering<br>
Faculty of Industrial Engineering<br>
Course of Operations Research 2

This repository holds the code and data of the project.

A 1 MW / 2 MWh battery trades on the DE-LU day-ahead market in 2024 at hourly resolution. The main
method is deterministic dynamic programming (DP-NL) with a nonlinear battery model: equivalent-circuit
losses, power-dependent converter efficiency and cycle-depth degradation. It is compared with four
baselines: a rule-based strategy (B1), a linearised MILP (B2), DP with the linearised model (B3, DP-LIN) and a
MILP with the piecewise-linear cycle-depth model of Xu et al. (2018) (B4).
Every schedule is replayed on the same nonlinear battery model, and its degradation cost is computed by
full rainflow counting.

## Reproduce everything with one command

The results were produced with Python 3.13 and the exact package versions in `requirements.txt`.

```bash
pip install -r requirements.txt          # Python 3.12 or newer
pip install -r requirements-compat.txt   # Python 3.10 or 3.11 (older, tested package versions)
python run_all.py            # about 20 minutes; the solver check of E0 takes about 8 of them
python run_all.py --verify   # same run, then checks every result file against results/manifest.json
```

Tested before release: `python run_all.py --verify` finds all 19 result files identical with Python 3.13 and
`requirements.txt`. With Python 3.10 and 3.11 and `requirements-compat.txt`, 18 files are identical and Table 10
differs in one column group, the realised results of B4 in 5 of its 19 rows, by at most 0.45 EUR per year (0.002%).
The cause is known: on a few days the segment MILP has several optimal schedules with the same planned profit, and
different HiGHS versions return different ones. `--verify` accepts this case only (B4 in Table 10, within 1 EUR and
0.01 percentage points) and says so; any other difference is reported as a mismatch. The check ignores line
endings, so it also passes on Windows. Both commands rewrite the files in `results/`; afterwards the solve-time columns show the
times measured on your computer, while every other value stays as published.

`run_all.py` runs the unit tests, prepares the data, runs experiments E0 to E5 and writes every table and
figure of the paper to `results/`. Nothing in the paper's Results section is produced by hand.

**What is reproduced exactly.** All methods are deterministic and E0 draws its 30 days with a fixed seed
(42), so with the package versions in `requirements.txt` every number in every table is identical between runs.
The only exception is solve time, which depends on the computer. `results/manifest.json` stores a SHA-256 hash of each result table with the
time columns removed and values rounded to six decimals, and `--verify` compares a fresh run with it.
Figures can differ by a few pixels if a different serif font is installed.

## Experiments (Table 3 of the paper)

| Experiment | Question | Output |
| --- | --- | --- |
| E0 Validation | Does DP-LIN reproduce the MILP optimum of the same linear model? Does DP-NL reproduce the optimum that the solver HiGHS finds for the same nonlinear grid model? | Table 6, Figure 9a |
| E1 Linearisation error (RQ1) | How far is the profit planned by the linear model from the profit it realises, and how do schedules differ? | Tables 7 and 8, Figures 3, 4 and 5 |
| E2 Main comparison (RQ2) | Realised profit, paired Wilcoxon tests and solve time of DP-NL against B1 to B4 | Table 9, Figures 6 and 7 |
| E3 Sensitivity | SOC grid, k_p, N_100, R, kappa_u, kappa_r; DP-NL against B2 and B4 | Table 10, Figures 8 and 9b |
| E4 State approximation | Option A (state = SOC) against option B (state = SOC and last turning point) and option C (state = SOC, search over a daily SOC ceiling) | Table 11, Figure 10 |
| E5 Baseline calibration | How far the results depend on the constant efficiency and reference depth given to the linear planners; one nonlinearity at a time | Table 12, Figure 11 |

## Layout

Equation, table and figure numbers refer to the paper.

| Path | Content | In the paper |
| --- | --- | --- |
| `src/config.py` | All base-case parameters, with sources | Table 5 |
| `src/battery.py` | SOC balance, internal-resistance losses, converter efficiency, transitions, replay simulator | Eqs. (2)–(5) |
| `src/degradation.py` | Stress function, rainflow counting (ASTM E1049), option A cost, linear cost, depth segments | Eqs. (6), (7), (10), (12), (13b) |
| `src/dp_solver.py` | Backward Bellman recursion (DP-NL, DP-LIN), option B (augmented state), option C (daily ceiling), the grid model as a linear program for HiGHS | Eqs. (8), (9), (11a)–(11d), (15) |
| `src/baselines.py` | B1 rule-based strategy, B2 linearised MILP and B4 segment MILP (HiGHS through SciPy) | Eqs. (13a), (13b) |
| `src/evaluate.py` | Replay on the nonlinear model, realised profit and metrics, paired Wilcoxon test | Eq. (14) |
| `src/data.py` | Loading and cleaning the Ember file, daily split, descriptive statistics | Section 3.6, Table 4 |
| `src/experiments.py` | Experiments E0–E5 and their summary tables | Tables 6–12 |
| `src/plots.py` | All figures | Figures 2–11 |
| `run_all.py` | One command for every result | |
| `phase4/make_fig12_table13.py` | Figure and table of the final phase, drawn from the files in `results/` and `data/` | Figure 12, Table 13 |
| `tests/test_core.py` | Unit tests: rainflow against the ASTM E1049 example, model round trip, DP plan against replay, option A against rainflow, DP-LIN against the MILP, option B costs against Eqs. (11a)–(11c), segment model against rainflow (Theorem 2 of Xu et al., 2018), segment MILP against its own path cost and against B2, option C against option A, DP-NL against HiGHS | |

## Outputs in `results/`

| File | Content |
| --- | --- |
| `tables/table4_price_statistics.csv` | Table 4 |
| `tables/table6_e0_validation.csv` | E0: DP-LIN against the MILP, Table 6(a) |
| `tables/table6b_e0_solver_check.csv` | E0: DP-NL against HiGHS on the same grid model, Table 6(b) |
| `tables/table7_e1_profit_gap.csv` | E1: planned against realised profit and its decomposition |
| `tables/table8_e1_schedule_metrics.csv` | E1: how the schedules differ |
| `tables/table9_e2_main_comparison.csv` | E2: annual totals, gain of DP-NL, Wilcoxon tests, solve time |
| `tables/table10_e3_sensitivity.csv` | E3 |
| `tables/table11_e4_state_options.csv` | E4 |
| `tables/table12_e5_baseline_calibration.csv` | E5 |
| `tables/tableS1_monthly_profit.csv` | Realised profit by month and half-year, gain of DP-NL over B2 and B4 (Figure 7) |
| `tables/tableS2_model_efficiency.csv` | One-way and round-trip efficiency of the nonlinear model by power and SOC |
| `tables/tableS3_model_constants.csv` | Derived constants quoted in the Methodology (nameplate efficiencies, c_lin, converter peak, B1 powers) |
| `tables/tableS4_hourly_price_profile.csv` | Average price by hour of day with the 10th-90th percentile band (Figure 2b) |
| `daily_results.csv` | One row per day and method: planned and realised metrics, solve time |
| `cycles.csv` | Every rainflow cycle of every realised schedule |
| `schedules.csv` | Hourly price, planned and realised power and SOC of every method |
| `e0_days.csv` | E0 per day and grid |
| `e0_solver_days.csv` | E0 per day: DP-NL and HiGHS on the same grid model |
| `results.xlsx` | All of the above in one Excel workbook, one sheet per file |
| `figures/*.png` | Figures 2–11 (300 dpi) |
| `manifest.json` | Hashes for `--verify` |

Column names: profits, revenues and costs in EUR; `efc` = equivalent full cycles (internal discharge
energy divided by capacity); `*_gain_pct` = relative difference of realised profit; `time_s` and `*_ms` =
solve time per day. Solve times exclude the one-off computation of the DP transition tables, which `table10` reports as `dpnl_table_build_time_ms`.

## Figure 12 and Table 13 in `phase4/`

`python phase4/make_fig12_table13.py` draws Figure 12 (gain by daily price spread) and Table 13 (main results with their
tested ranges). It only reads the published result files, solves no model and changes nothing in `results/`. Its outputs
are `fig12_gain_by_spread.png`, `table13_main_results.csv` and `fig12_table13.xlsx`, stored next to the script.

## Assumptions

Parameters taken from the literature are cited next to each value in `src/config.py`. The stress exponent
`k_p` was fitted to NMC cells in its sources and is applied here to an LFP system. Three further groups
are assumptions of this study and are varied in the sensitivity analysis: the shape and size of the
SOC dependence of the internal resistance (`kappa_u`, `kappa_r`), the cycle life at full depth
(`N_100`) and the battery replacement cost (`R_rep`). Prices are assumed known for the whole day
(perfect foresight of the day-ahead auction result), and the battery is a price-taker.

## Data

Hourly day-ahead prices for Germany (DE-LU bidding zone) from Ember, *European Wholesale Electricity
Price Data* (https://ember-energy.org/data/european-wholesale-electricity-price-data/), sourced from
the ENTSO-E Transparency Platform. Ember releases the data under CC BY 4.0, and the files in `data/`
are redistributed under the same licence with attribution to Ember. `data/raw/README.txt` records the
download date, coverage and SHA-256 checksum of the raw file. The code is MIT-licensed (`LICENSE`).

## Cite

See `CITATION.cff`. Every release is archived on Zenodo. All versions:
[10.5281/zenodo.24965552](https://doi.org/10.5281/zenodo.24965552); version 0.2.2:
[10.5281/zenodo.25594882](https://doi.org/10.5281/zenodo.25594882); version 0.2.1:
[10.5281/zenodo.25443279](https://doi.org/10.5281/zenodo.25443279); version 0.2.0:
[10.5281/zenodo.25442211](https://doi.org/10.5281/zenodo.25442211); version 0.1.0:
[10.5281/zenodo.24965553](https://doi.org/10.5281/zenodo.24965553).
