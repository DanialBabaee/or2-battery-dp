import numpy as np
from src.config import DEFAULT as bp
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
    lam = synthetic_prices(1, seed=3)[0][1]
    sol = dps.solve_day(lam, bp)
    soc, _ = bat.simulate_ac_schedule(sol["p_ac"], bp)
    assert np.allclose(soc, sol["soc"], atol=1e-6)
    r = ev.evaluate_schedule(lam, sol["p_ac"], bp)
    assert abs(r["soc_end_dev"]) < 1e-6


def test_optionA_full_cycle_matches_rainflow():
    # a single cycle starting at the top of the window: option A cost == rainflow cost
    path = np.array([0.9, 0.7, 0.4, 0.2, 0.5, 0.9])
    cA = sum(float(deg.cost_option_A(a, b, bp)) for a, b in zip(path[:-1], path[1:]))
    cR, _, _ = deg.rainflow_cost(path, bp)
    assert abs(cA - cR) / cR < 1e-9, (cA, cR)


if __name__ == "__main__":
    for f in [test_rainflow_astm_example, test_transition_roundtrip, test_dp_plan_equals_simulation,
              test_optionA_full_cycle_matches_rainflow]:
        f(); print("ok", f.__name__)
