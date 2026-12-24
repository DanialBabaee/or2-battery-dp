"""Deterministic dynamic programming for one day of battery scheduling (backward Bellman recursion).

Stage t = 0..T-1 (hours; t = 1..T in the paper), state = SOC on a grid S = {s_min, s_min+ds, ..., s_max},
decision = next state s' (equivalently the AC power p_ac(s, s')), reward = lambda_t p_ac dt - c_deg.

    V_T(s)  = 0 if s = s0 else -inf                                        (terminal condition, Eq. 9)
    V_t(s)  = max_{s' in A(s)} { lambda_t p(s, s') dt - c(s, s') + V_{t+1}(s') }   (Bellman, Eqs. 8-9)

Models (which p(.) and c(.) are used):
  'nonlinear_A' : nonlinear efficiency + degradation option A        -> main method (DP-NL)
  'linear'      : constant efficiency + linear throughput degradation -> baseline B3 (DP-LIN, E0 check vs MILP)
  'nonlinear_efficiency_linear_degradation', 'linear_efficiency_option_A' : one nonlinearity at a time (E5)
Option B (augmented state with last turning point, Eqs. 11a-11c) is solved by solve_day_optionB.
Option C (search over a daily SOC ceiling, Eq. 11d) is solved by solve_day_optionC.
"""
import time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .config import BatteryParams, DEFAULT, GridParams, DEFAULT_GRID
from . import battery as bat
from . import degradation as deg


def soc_grid(bp: BatteryParams, gp: GridParams):
    n = int(round((bp.s_max - bp.s_min) / gp.ds)) + 1
    return np.linspace(bp.s_min, bp.s_max, n)


def _transition_tables(bp: BatteryParams, gp: GridParams, model: str):
    """Precompute AC power P[i, j] and degradation cost C[i, j] for moving from grid state i to j."""
    S = soc_grid(bp, gp)
    si, sj = np.meshgrid(S, S, indexing="ij")
    if model == "nonlinear_A":
        P = bat.ac_power_for_transition(si, sj, bp)
        C = deg.cost_option_A(si, sj, bp)
    elif model == "linear":
        eta_c, eta_d = bat.lin_efficiencies(bp)
        p_int = -(sj - si) * bp.E_nom / bp.dt
        P = np.where(p_int > 0, p_int * eta_d, p_int / eta_c)
        P = np.where(np.abs(P) <= bp.P_max + 1e-9, P, np.nan)
        C = deg.linear_cost_transition(si, sj, bp)
    elif model == "nonlinear_efficiency_linear_degradation":      # E5: isolates the efficiency effect
        P = bat.ac_power_for_transition(si, sj, bp)
        C = deg.linear_cost_transition(si, sj, bp)
    elif model == "linear_efficiency_option_A":                   # E5: isolates the degradation effect
        P = _transition_tables(bp, gp, "linear")[1]
        C = deg.cost_option_A(si, sj, bp)
    else:
        raise ValueError(model)
    return S, P, C


_TABLE_CACHE = {}


def get_tables(bp: BatteryParams = DEFAULT, gp: GridParams = DEFAULT_GRID, model="nonlinear_A"):
    key = (bp, gp, model)
    if key not in _TABLE_CACHE:
        _TABLE_CACHE[key] = _transition_tables(bp, gp, model)
    return _TABLE_CACHE[key]


def solve_day(prices, bp: BatteryParams = DEFAULT, gp: GridParams = DEFAULT_GRID, model="nonlinear_A"):
    """Solve one day. Returns dict with SOC path, AC schedule, planned objective and solve time."""
    t0 = time.perf_counter()
    lam = np.asarray(prices, dtype=float)
    T = len(lam)
    S, P, C = get_tables(bp, gp, model)
    n = len(S)
    feasible = ~np.isnan(P)
    P0 = np.where(feasible, P, 0.0)
    j0 = int(np.argmin(np.abs(S - bp.s0)))

    V = np.full(n, -np.inf)
    V[j0] = 0.0                                  # terminal condition: SOC_T = s0
    policy = np.zeros((T, n), dtype=np.int32)
    for t in range(T - 1, -1, -1):               # backward recursion
        Q = lam[t] * P0 * bp.dt - C + V[None, :]
        Q = np.where(feasible, Q, -np.inf)
        policy[t] = np.argmax(Q, axis=1)
        V = Q[np.arange(n), policy[t]]
    # forward pass
    idx = np.empty(T + 1, dtype=np.int32)
    idx[0] = j0
    for t in range(T):
        idx[t + 1] = policy[t, idx[t]]
    soc = S[idx]
    p_ac = P0[idx[:-1], idx[1:]]
    planned = float(V[j0])
    return dict(soc=soc, p_ac=p_ac, planned_obj=planned,
                planned_rev=float(np.sum(lam * p_ac) * bp.dt),
                planned_deg=float(np.sum(C[idx[:-1], idx[1:]])),
                time=time.perf_counter() - t0, n_states=n)


# ---------------------------------------------------------------- the same model given to a general solver (E0)
def solve_day_lp(prices, bp: BatteryParams = DEFAULT, gp: GridParams = DEFAULT_GRID, model="nonlinear_A"):
    """The grid model of solve_day written as a linear program (Eq. 15) and solved with HiGHS. Used only in E0.

    Variable x[t, a] >= 0 for hour t and admissible move a = (i -> j), with reward lambda_t p(i, j) dt - c(i, j).
    One balance row per hour and grid state: moves that leave the state minus moves that entered it equal 1 at the
    start (hour 1, s0), -1 at the end (hour T + 1, s0) and 0 elsewhere. The constraints describe a path through a
    network, so an optimal solution with x in {0, 1} exists and is one SOC path. No Bellman recursion is involved.
    """
    t0 = time.perf_counter()
    lam = np.asarray(prices, dtype=float)
    T = len(lam)
    S, P, C = get_tables(bp, gp, model)
    n = len(S)
    j0 = int(np.argmin(np.abs(S - bp.s0)))
    i, j = np.nonzero(~np.isnan(P))                                    # admissible moves A(s)
    m = len(i)
    reward = np.repeat(lam, m) * np.tile(P[i, j], T) * bp.dt - np.tile(C[i, j], T)
    var, hour, one = np.arange(T * m), np.repeat(np.arange(T), m), np.ones(T * m)
    A = coo_matrix((np.concatenate([one, -one]),
                    (np.concatenate([hour * n + np.tile(i, T), (hour + 1) * n + np.tile(j, T)]),
                     np.concatenate([var, var]))), shape=((T + 1) * n, T * m)).tocsr()
    b = np.zeros((T + 1) * n)
    b[j0], b[T * n + j0] = 1.0, -1.0
    res = linprog(-reward, A_eq=A, b_eq=b, bounds=(0, None), method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    x = res.x
    return dict(planned_obj=float(-res.fun), integral=bool(np.minimum(np.abs(x), np.abs(1 - x)).max() < 1e-6),
                p_ac=x.reshape(T, m) @ P[i, j], time=time.perf_counter() - t0, n_moves=m)


# ---------------------------------------------------------------- option B (augmented state)
def solve_day_optionB(prices, bp: BatteryParams = DEFAULT, gp: GridParams = DEFAULT_GRID):
    """DP with state (SOC index i, index k of the SOC at the last turning point).

    The open half-cycle runs from S[k] to S[i]. Reversing direction closes it at cost 0.5 R E Phi(|S[i]-S[k]|).
    Terminal: the residual half-cycle is closed as well. State space n^2 (curse of dimensionality).
    """
    t0 = time.perf_counter()
    lam = np.asarray(prices, dtype=float)
    T = len(lam)
    S, P, _ = get_tables(bp, gp, "nonlinear_A")
    n = len(S)
    feasible = ~np.isnan(P)
    P0 = np.where(feasible, P, 0.0)
    j0 = int(np.argmin(np.abs(S - bp.s0)))
    RE = bp.R_rep * bp.E_nom
    half = 0.5 * RE * deg.phi(np.abs(S[:, None] - S[None, :]), bp)     # half[i,k]

    I = np.arange(n)[:, None, None]
    K = np.arange(n)[None, :, None]
    J = np.arange(n)[None, None, :]
    d_open = np.sign(I - K)                       # direction of open half-cycle
    move = np.sign(J - I)
    reverse = (d_open != 0) & (move != 0) & (move != d_open)
    k_next = np.where(reverse | (d_open == 0), I, K)          # new turning point index
    k_next = np.broadcast_to(k_next, (n, n, n))
    close_cost = np.where(reverse, half[I, K], 0.0)           # (n, n, n)
    close_cost = np.broadcast_to(close_cost, (n, n, n))
    feas3 = np.broadcast_to(feasible[:, None, :], (n, n, n))
    P3 = np.broadcast_to(P0[:, None, :], (n, n, n))
    Jb = np.broadcast_to(J, (n, n, n))

    V = np.full((n, n), -np.inf)                 # V[i, k]
    V[j0, :] = -half[j0, :]                      # terminal: close residual half-cycle
    pol = np.zeros((T, n, n), dtype=np.int32)
    for t in range(T - 1, -1, -1):
        Q = lam[t] * P3 * bp.dt - close_cost + V[Jb, k_next]
        Q = np.where(feas3, Q, -np.inf)
        pol[t] = np.argmax(Q, axis=2)
        V = np.take_along_axis(Q, pol[t][:, :, None], axis=2)[:, :, 0]
    i, k = j0, j0
    idx = [i]
    for t in range(T):
        j = pol[t, i, k]
        k = int(k_next[i, k, j])
        i = int(j)
        idx.append(i)
    idx = np.array(idx)
    p_ac = P0[idx[:-1], idx[1:]]
    planned = float(V[j0, j0])
    planned_rev = float(np.sum(lam * p_ac) * bp.dt)
    return dict(soc=S[idx], p_ac=p_ac, planned_obj=planned, planned_rev=planned_rev,
                planned_deg=planned_rev - planned, time=time.perf_counter() - t0, n_states=n * n)


# ---------------------------------------------------------------- option C (daily SOC ceiling)
def _ceiling_costs(bp: BatteryParams, gp: GridParams):
    key = (bp, gp, "ceiling")
    if key not in _TABLE_CACHE:
        S, _, _ = get_tables(bp, gp, "nonlinear_A")
        j0 = int(np.argmin(np.abs(S - bp.s0)))
        _TABLE_CACHE[key] = [(k + 1, deg.cost_option_A(S[:k + 1, None], S[None, :k + 1], bp, top=S[k]))
                             for k in range(len(S) - 1, j0 - 1, -1)]      # from s_max down to s0
    return _TABLE_CACHE[key]


def solve_day_optionC(prices, bp: BatteryParams = DEFAULT, gp: GridParams = DEFAULT_GRID):
    """Option A solved once for every ceiling m in {s0, ..., s_max}: the SOC may not exceed m and depth is measured
    from m. Each candidate schedule is priced with full rainflow counting (Eq. 1) and the best one is kept.

    The state stays one-dimensional. The ceiling m = s_max is option A itself, so the result is never worse than
    DP-NL on the nonlinear model.
    """
    t0 = time.perf_counter()
    lam = np.asarray(prices, dtype=float)
    T = len(lam)
    S, P, _ = get_tables(bp, gp, "nonlinear_A")
    feasible = ~np.isnan(P)
    P0 = np.where(feasible, P, 0.0)
    R0 = np.where(feasible, 0.0, -np.inf)
    j0 = int(np.argmin(np.abs(S - bp.s0)))
    best = None
    for n, C in _ceiling_costs(bp, gp):
        Pn, base = P0[:n, :n], R0[:n, :n] - C
        V = np.full(n, -np.inf); V[j0] = 0.0
        policy = np.zeros((T, n), dtype=np.int32)
        for t in range(T - 1, -1, -1):
            Q = lam[t] * bp.dt * Pn + base + V[None, :]
            policy[t] = np.argmax(Q, axis=1)
            V = Q[np.arange(n), policy[t]]
        idx = np.empty(T + 1, dtype=np.int32); idx[0] = j0
        for t in range(T):
            idx[t + 1] = policy[t, idx[t]]
        p_ac = P0[idx[:-1], idx[1:]]
        rev = float(np.sum(lam * p_ac) * bp.dt)
        cost = deg.rainflow_cost(S[idx], bp)[0]
        if best is None or rev - cost > best["planned_obj"] + 1e-9:
            best = dict(soc=S[idx], p_ac=p_ac, planned_obj=rev - cost, planned_rev=rev, planned_deg=cost,
                        ceiling=float(S[n - 1]), n_states=len(S))
    best["time"] = time.perf_counter() - t0
    return best
