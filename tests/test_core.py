"""Unit tests. Run with:  python -m tests.test_core   (run_all.py also runs them first)."""
import numpy as np
from src.config import DEFAULT as bp, GridParams
from src import battery as bat, degradation as deg, dp_solver as dps, baselines as bl, evaluate as ev
from src.data import synthetic_prices


def test_rainflow_astm_example():
    # ASTM E1049-85 Fig. 6 example: expected counts by range
    x = [-2, 1, -3, 5, -1, 3, -4, 4, -2]
    cyc = deg.rainflow(x)
    tally = {}
    for r, c in cyc:
        tally[r] = tally.get(r, 0) + c
    assert tally == {3: 0.5, 4: 1.5, 6: 0.5, 8: 1.0, 9: 0.5}, tally


def test_transition_roundtrip():
    # power for a transition, replayed on the simulator, must reproduce the transition
    for s, s2 in [(0.5, 0.3), (0.5, 0.75), (0.2, 0.6), (0.85, 0.5), (0.5, 0.5)]:
        p = float(bat.ac_power_for_transition(s, s2, bp))
        soc, _ = bat.simulate_ac_schedule([p], bp, s_init=s)
        assert abs(soc[-1] - s2) < 1e-6, (s, s2, soc[-1])


def test_dp_plan_equals_simulation():
    # the DP-NL schedule replayed on the nonlinear model follows the planned SOC path exactly
    lam = synthetic_prices(1, seed=3)[0][1]
    sol = dps.solve_day(lam, bp)
    soc, _ = bat.simulate_ac_schedule(sol["p_ac"], bp)
    assert np.allclose(soc, sol["soc"], atol=1e-6)
    r = ev.evaluate_schedule(lam, sol["p_ac"], bp)
    assert abs(r["soc_end_dev"]) < 1e-6
    assert abs(sol["planned_rev"] - sol["planned_deg"] - sol["planned_obj"]) < 1e-6


def test_optionA_full_cycle_matches_rainflow():
    # a single cycle starting at the top of the window: option A cost == rainflow cost
    path = np.array([0.9, 0.7, 0.4, 0.2, 0.5, 0.9])
    cA = sum(float(deg.cost_option_A(a, b, bp)) for a, b in zip(path[:-1], path[1:]))
    cR, _, _ = deg.rainflow_cost(path, bp)
    assert abs(cA - cR) / cR < 1e-9, (cA, cR)


def test_dp_lin_matches_milp():
    # E0 in miniature: DP-LIN never beats the MILP optimum of the same model and is close on a fine grid
    for d, lam in synthetic_prices(5, seed=7):
        dp = dps.solve_day(lam, bp, GridParams(ds=0.005), "linear")
        mi = bl.milp_linear(lam, bp)
        assert dp["planned_obj"] <= mi["planned_obj"] + 1e-6
        assert mi["planned_obj"] - dp["planned_obj"] <= 0.01 * abs(mi["planned_obj"]) + 0.5


def test_optionB_transitions():
    # option B with a flat price: no trade, zero cost; its planned objective is revenue minus half-cycle costs
    flat = np.full(24, 50.0)
    sol = dps.solve_day_optionB(flat, bp, GridParams(ds=0.05))
    assert abs(sol["planned_obj"]) < 1e-9 and np.allclose(sol["soc"], bp.s0)
    lam = synthetic_prices(1, seed=11)[0][1]
    sol = dps.solve_day_optionB(lam, bp, GridParams(ds=0.05))
    # recompute the half-cycle costs of the returned path with Eqs. (11a)-(11c)
    s, k, cost = sol["soc"][0], sol["soc"][0], 0.0
    for s_next in sol["soc"][1:]:
        d, m = np.sign(round((s - k) / 0.05)), np.sign(round((s_next - s) / 0.05))
        rev = d != 0 and m != 0 and m != d
        if rev:
            cost += 0.5 * bp.R_rep * bp.E_nom * float(deg.phi(abs(s - k), bp))
        if rev or d == 0:
            k = s
        s = s_next
    cost += 0.5 * bp.R_rep * bp.E_nom * float(deg.phi(abs(s - k), bp))   # terminal closing
    assert abs(cost - sol["planned_deg"]) < 1e-6, (cost, sol["planned_deg"])


if __name__ == "__main__":
    for f in [test_rainflow_astm_example, test_transition_roundtrip, test_dp_plan_equals_simulation,
              test_optionA_full_cycle_matches_rainflow, test_dp_lin_matches_milp, test_optionB_transitions]:
        f(); print("ok", f.__name__)
