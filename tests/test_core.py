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


def _rainflow_discharge_cost(path):
    """Benchmark cost of Xu et al. (2018b, Eq. 43): full cycles and discharge half cycles count fully, charge half
    cycles do not count, and the initial energy is treated as charged from the empty window."""
    st, dmg = [], 0.0
    for p in deg.turning_points(np.r_[bp.s_min, path]):
        st.append(p)
        while len(st) >= 3 and abs(st[-1] - st[-2]) >= abs(st[-2] - st[-3]):
            Y = abs(st[-2] - st[-3])
            if len(st) == 3:
                dmg += float(deg.phi(Y, bp)) if st[1] < st[0] else 0.0
                st.pop(0)
            else:
                dmg += float(deg.phi(Y, bp))
                last = st.pop(); st.pop(); st.pop(); st.append(last)
    dmg += sum(float(deg.phi(a - b, bp)) for a, b in zip(st[:-1], st[1:]) if b < a)
    return dmg * bp.R_rep * bp.E_nom


def test_segment_model_matches_rainflow():
    # Theorem 2 of Xu et al. (2018b): on paths between segment borders the segment cost equals the rainflow benchmark
    rng = np.random.default_rng(0)
    for _ in range(50):
        path = np.r_[0.5, 0.1 + 0.05 * rng.integers(0, 17, 12), 0.5]
        assert abs(deg.segment_cost_of_path(path, bp) - _rainflow_discharge_cost(path)) < 1e-8


def test_segment_milp():
    # planned cost of the segment MILP equals the segment cost of its own path; terminal SOC and power limits hold;
    # with one segment the model collapses to B2
    for d, lam in synthetic_prices(3, seed=5):
        r = bl.milp_segments(lam, bp)
        assert abs(r["planned_deg"] - deg.segment_cost_of_path(r["soc_plan"], bp)) < 1e-4
        assert abs(r["soc_plan"][-1] - bp.s0) < 1e-6 and np.abs(r["p_ac"]).max() <= bp.P_max + 1e-6
        one, b2 = bl.milp_segments(lam, bp.with_(n_segments=1)), bl.milp_linear(lam, bp)
        assert abs(one["planned_obj"] - b2["planned_obj"]) < 1e-4


def test_optionC_dominates_A():
    # option C includes option A (ceiling s_max), so its realised profit is never lower; its plan equals its replay
    for d, lam in synthetic_prices(5, seed=9):
        a = ev.evaluate_schedule(lam, dps.solve_day(lam, bp)["p_ac"], bp)["profit"]
        c = dps.solve_day_optionC(lam, bp)
        rc = ev.evaluate_schedule(lam, c["p_ac"], bp)
        assert rc["profit"] >= a - 1e-6 and abs(rc["profit"] - c["planned_obj"]) < 1e-6
        assert c["soc"].max() <= c["ceiling"] + 1e-9


def test_dp_matches_solver():
    # the grid model of DP-NL solved by HiGHS as an LP (Eq. 15) has the same optimum, and its solution is one path
    for d, lam in synthetic_prices(3, seed=13):
        a, b = dps.solve_day(lam, bp), dps.solve_day_lp(lam, bp)
        assert abs(a["planned_obj"] - b["planned_obj"]) < 1e-6 and b["integral"]


if __name__ == "__main__":
    for f in [test_rainflow_astm_example, test_transition_roundtrip, test_dp_plan_equals_simulation,
              test_optionA_full_cycle_matches_rainflow, test_dp_lin_matches_milp, test_optionB_transitions,
              test_segment_model_matches_rainflow, test_segment_milp, test_optionC_dominates_A,
              test_dp_matches_solver]:
        f(); print("ok", f.__name__)
