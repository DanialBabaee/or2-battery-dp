"""Baselines.

B1  rule-based: move the energy between s0 and s_max once a day, charging in the k cheapest hours and discharging
    in the k most expensive hours with equal power blocks (0.441 MW and 0.360 MW in the base case); trades only if the price spread covers nameplate losses and the linear degradation cost
    (cf. TOU rule in Omar, 2026; fixed buy/sell blocks in Walawalkar et al., 2007).
B2  MILP with the linearised battery model: constant efficiencies + throughput degradation cost,
    binary variable preventing simultaneous charge/discharge (Hesse et al., 2019; Grimaldi et al., 2024;
    Puech et al., 2023). Solved with HiGHS through scipy.optimize.milp.
B3  deterministic DP with the same linearised model -> dp_solver.solve_day(model='linear').
B4  MILP with constant efficiencies and the piecewise-linear cycle-depth degradation model of Xu et al. (2018b):
    the usable window is split into 16 depth segments, each with its own stored energy and marginal cost.
"""
import time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix, lil_matrix

from .config import BatteryParams, DEFAULT
from . import battery as bat
from . import degradation as deg


def rule_based(prices, bp: BatteryParams = DEFAULT, k=2):
    """Move the energy between s0 and s_max once per day: charge it in the k cheapest hours and
    discharge it in the k most expensive hours (in whatever chronological order they occur).
    Block energy dE = (s_max - s0) E keeps the SOC inside the window for any ordering and returns
    the battery to s0 under nameplate efficiencies."""
    t0 = time.perf_counter()
    lam = np.asarray(prices, dtype=float)
    T = len(lam)
    eta_c, eta_d = bat.lin_efficiencies(bp)
    c_lin = deg.linear_cost_per_mwh(bp)
    dE = (bp.s_max - bp.s0) * bp.E_nom
    p_c = min(bp.P_max, dE / (k * eta_c * bp.dt))
    p_d = min(bp.P_max, dE * eta_d / (k * bp.dt))
    order = np.argsort(lam, kind="stable")
    cheap, dear = order[:k], order[::-1][:k]
    p = np.zeros(T)
    # trade only if the spread covers nameplate losses and the linear degradation cost
    spread_ok = lam[dear].mean() * eta_d - lam[cheap].mean() / eta_c - c_lin > 0
    if spread_ok and len(np.intersect1d(cheap, dear)) == 0:
        p[cheap] = -p_c
        p[dear] = p_d
    return dict(p_ac=p, time=time.perf_counter() - t0, planned_obj=np.nan, planned_rev=np.nan, planned_deg=np.nan)


def milp_linear(prices, bp: BatteryParams = DEFAULT, time_limit=60.0):
    """Linearised MILP (Eq. 13). Variables per hour: pc, pd (AC, MW), u (binary); SOC e_1..e_T (MWh)."""
    t0 = time.perf_counter()
    lam = np.asarray(prices, dtype=float)
    T = len(lam)
    eta_c, eta_d = bat.lin_efficiencies(bp)
    c_lin = deg.linear_cost_per_mwh(bp)
    dt, E = bp.dt, bp.E_nom
    # variable layout: [pc(T), pd(T), u(T), e(T)]  (e_t = energy after hour t)
    nv = 4 * T
    ipc, ipd, iu, ie = 0, T, 2 * T, 3 * T
    c = np.zeros(nv)
    c[ipc:ipc + T] = lam * dt                     # minimise cost  -> buy
    c[ipd:ipd + T] = -lam * dt + c_lin * dt / eta_d  # sell revenue minus linear degradation cost on internal discharge energy
    A = lil_matrix((3 * T, nv))
    lb, ub = [], []
    r = 0
    e0 = bp.s0 * E
    for t in range(T):                            # energy balance
        A[r, ie + t] = 1.0
        if t > 0:
            A[r, ie + t - 1] = -1.0
        A[r, ipc + t] = -eta_c * dt
        A[r, ipd + t] = dt / eta_d
        rhs = e0 if t == 0 else 0.0
        lb.append(rhs); ub.append(rhs); r += 1
    for t in range(T):                            # pc <= P u ; pd <= P (1-u)
        A[r, ipc + t] = 1.0; A[r, iu + t] = -bp.P_max; lb.append(-np.inf); ub.append(0.0); r += 1
        A[r, ipd + t] = 1.0; A[r, iu + t] = bp.P_max; lb.append(-np.inf); ub.append(bp.P_max); r += 1
    lo = np.zeros(nv); hi = np.zeros(nv)
    hi[ipc:ipc + T] = bp.P_max
    hi[ipd:ipd + T] = bp.P_max
    hi[iu:iu + T] = 1.0
    lo[ie:ie + T] = bp.s_min * E
    hi[ie:ie + T] = bp.s_max * E
    lo[ie + T - 1] = hi[ie + T - 1] = e0          # terminal SOC = s0
    integ = np.zeros(nv); integ[iu:iu + T] = 1
    res = milp(c, constraints=LinearConstraint(A.tocsr(), lb, ub), integrality=integ,
               bounds=Bounds(lo, hi), options=dict(time_limit=time_limit, mip_rel_gap=1e-9, disp=False))
    if res.x is None:
        raise RuntimeError(f"MILP failed: {res.message}")
    x = res.x
    p = x[ipd:ipd + T] - x[ipc:ipc + T]
    soc_plan = np.concatenate([[bp.s0], x[ie:ie + T] / E])
    planned_deg = float(c_lin * np.sum(x[ipd:ipd + T]) * dt / eta_d)
    return dict(p_ac=p, soc_plan=soc_plan, planned_obj=float(-res.fun),
                planned_rev=float(np.sum(lam * p) * dt), planned_deg=planned_deg,
                time=time.perf_counter() - t0, status=res.message)


def milp_segments(prices, bp: BatteryParams = DEFAULT, time_limit=60.0):
    """Segment MILP (B4, Eqs. 13a-13b). Variables per hour: internal charge c[t,j] and discharge d[t,j] and stored
    energy e[t,j] of every depth segment j (MWh), and one binary u[t] (1 = charging).

    Convex marginal costs make the solver use the shallowest segment first, so depth is counted from the start of
    each cycle, as in rainflow counting. The initial energy fills the shallowest segments (Xu et al., 2018b, Eq. 39).
    """
    t0 = time.perf_counter()
    lam = np.asarray(prices, dtype=float)
    T = len(lam)
    eta_c, eta_d = bat.lin_efficiencies(bp)
    width, cj = deg.segment_costs(bp)
    J, dt, E = len(cj), bp.dt, bp.E_nom
    cap = width * E
    n = T * J
    ic, idd, ie, iu = 0, n, 2 * n, 3 * n
    nv = 3 * n + T
    cost = np.zeros(nv)
    cost[ic:ic + n] = np.repeat(lam / eta_c, J)                       # buy AC energy
    cost[idd:idd + n] = np.repeat(-lam * eta_d, J) + np.tile(cj, T)   # sell AC energy, pay segment degradation
    e_init = np.clip((bp.s0 - bp.s_min) * E - cap * np.arange(J), 0.0, cap)
    k = np.arange(n)                                                  # row of the balance of (t, j)
    tt = np.repeat(np.arange(T), J)
    one = np.ones(n)
    rows = [k, k, k, k[J:], n + tt, n + np.arange(T), n + T + tt, n + T + np.arange(T), np.full(J, n + 2 * T)]
    cols = [ie + k, ic + k, idd + k, ie + k[:-J], ic + k, iu + np.arange(T), idd + k, iu + np.arange(T),
            ie + np.arange(n - J, n)]
    vals = [one, -one, one, -one[J:], one / (eta_c * dt), np.full(T, -bp.P_max), one * eta_d / dt,
            np.full(T, bp.P_max), np.ones(J)]
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(n + 2 * T + 1, nv)).tocsr()
    bal = np.zeros(n); bal[:J] = e_init
    e_end = (bp.s0 - bp.s_min) * E                                    # terminal SOC = s0
    lb = np.concatenate([bal, np.full(2 * T, -np.inf), [e_end]])
    ub = np.concatenate([bal, np.zeros(T), np.full(T, bp.P_max), [e_end]])
    hi = np.full(nv, np.inf); hi[ie:ie + n] = cap; hi[iu:] = 1.0
    integ = np.zeros(nv); integ[iu:] = 1
    res = milp(cost, constraints=LinearConstraint(A, lb, ub), integrality=integ, bounds=Bounds(np.zeros(nv), hi),
               options=dict(time_limit=time_limit, mip_rel_gap=1e-9, disp=False))
    if res.x is None or res.status != 0:
        raise RuntimeError(f"segment MILP failed: {res.message}")
    c = res.x[ic:ic + n].reshape(T, J)
    d = res.x[idd:idd + n].reshape(T, J)
    p = d.sum(axis=1) * eta_d / dt - c.sum(axis=1) / (eta_c * dt)
    soc_plan = bp.s0 + np.concatenate([[0.0], np.cumsum(c.sum(axis=1) - d.sum(axis=1))]) / E
    return dict(p_ac=p, soc_plan=soc_plan, planned_obj=float(-res.fun), planned_rev=float(np.sum(lam * p) * dt),
                planned_deg=float((d @ cj).sum()), time=time.perf_counter() - t0, status=res.message)
