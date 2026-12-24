"""Cycle-depth degradation: stress function, rainflow evaluation (ex post), and planning costs used inside DP.

Phi(d)   = d^k_p / N_100                fraction of battery life consumed by one full cycle of depth d (Eq. 6)
cost     = R_rep * E_nom * damage       rainflow degradation cost (Eq. 7); R_rep is in EUR/MWh (= 10^3 R)

Inside DP (planning): option A (state = SOC only) or option B (state = SOC + last turning point).
Ex post (evaluation, every method): full rainflow counting on the realised SOC path (ASTM E1049).
"""
import numpy as np
from .config import BatteryParams, DEFAULT


def phi(depth, bp: BatteryParams = DEFAULT):
    d = np.clip(np.asarray(depth, dtype=float), 0.0, 1.0)
    return d ** bp.k_p / bp.N_100


# ---------------------------------------------------------------- rainflow (ASTM E1049-85, 5.4.4)
def turning_points(x, tol=1e-9):
    """Reduce a series to its reversals (peaks and valleys), keeping the end points."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return x.copy()
    pts = [x[0]]
    direction = 0
    for v in x[1:]:
        dv = v - pts[-1]
        if abs(dv) <= tol:
            continue
        d = 1 if dv > 0 else -1
        if direction == 0 or d == direction:
            if direction == 0:
                pts.append(v)
            else:
                pts[-1] = v
            direction = d
        else:
            pts.append(v)
            direction = d
    return np.array(pts)


def rainflow(x):
    """Rainflow counting. Returns list of (range, count) with count 1.0 (full) or 0.5 (half)."""
    pts = list(turning_points(x))
    stack, out = [], []
    for p in pts:
        stack.append(p)
        while len(stack) >= 3:
            X = abs(stack[-1] - stack[-2])
            Y = abs(stack[-2] - stack[-3])
            if X < Y:
                break
            if len(stack) == 3:          # Y contains the starting point -> half cycle
                out.append((Y, 0.5))
                stack.pop(0)
            else:
                out.append((Y, 1.0))
                last = stack.pop()
                stack.pop()
                stack.pop()
                stack.append(last)
    for i in range(len(stack) - 1):       # residue -> half cycles
        out.append((abs(stack[i + 1] - stack[i]), 0.5))
    return out


def cycle_depths(soc_path):
    """Rainflow cycle depths and weights as two arrays (depth, count)."""
    cyc = rainflow(soc_path)
    if not cyc:
        return np.zeros(0), np.zeros(0)
    return np.array([c[0] for c in cyc]), np.array([c[1] for c in cyc])


def rainflow_damage(soc_path, bp: BatteryParams = DEFAULT):
    cycles = rainflow(soc_path)
    if not cycles:
        return 0.0, cycles
    rng = np.array([c[0] for c in cycles])
    cnt = np.array([c[1] for c in cycles])
    return float(np.sum(cnt * phi(rng, bp))), cycles


def rainflow_cost(soc_path, bp: BatteryParams = DEFAULT):
    dmg, cycles = rainflow_damage(soc_path, bp)
    return bp.R_rep * bp.E_nom * dmg, dmg, cycles


# ---------------------------------------------------------------- planning costs inside DP
def cost_option_A(s, s_next, bp: BatteryParams = DEFAULT, top=None):
    """Option A (Markov in SOC): marginal depth cost relative to the top of the window (Eq. 10).

    c_A(s, s') = R E max{0, Phi(top - s') - Phi(top - s)}   (charged only when depth increases), top = s_max.
    Option C (Eq. 11d) calls it with a lower ceiling as top.
    """
    s = np.asarray(s, dtype=float)
    s_next = np.asarray(s_next, dtype=float)
    top = bp.s_max if top is None else top
    inc = phi(top - s_next, bp) - phi(top - s, bp)
    return bp.R_rep * bp.E_nom * np.maximum(inc, 0.0)


def linear_cost_per_mwh(bp: BatteryParams = DEFAULT):
    """Throughput cost c_lin of the linearised model [EUR per MWh of internal discharge energy] (Eq. 12).

    Calibrated so that one cycle of the reference depth costs exactly what the nonlinear model says.
    """
    d = bp.lin_deg_ref_depth
    return bp.R_rep * float(phi(d, bp)) / d


def segment_costs(bp: BatteryParams = DEFAULT):
    """Cycle-depth segments of Xu et al. (2018b) for the MILP baseline B4 (Eq. 13b).

    Returns (depth width of a segment, marginal cost of each segment in EUR per MWh of internal discharge energy).
    The usable window is split into equal segments, ordered from the shallowest to the deepest.
    """
    J = bp.n_segments
    edges = np.linspace(0.0, bp.s_max - bp.s_min, J + 1)
    width = (bp.s_max - bp.s_min) / J
    return width, bp.R_rep * np.diff(phi(edges, bp)) / width


def segment_cost_of_path(soc_path, bp: BatteryParams = DEFAULT):
    """Degradation cost that the segment model assigns to a given SOC path (used in the tests).

    Energy is charged to and discharged from the shallowest available segment first (Xu et al., 2018b, Theorem 1).
    """
    width, c = segment_costs(bp)
    cap = width * bp.E_nom
    left = (soc_path[0] - bp.s_min) * bp.E_nom
    e = np.zeros(len(c))
    for j in range(len(c)):
        e[j] = min(cap, max(left, 0.0)); left -= e[j]
    cost = 0.0
    for a, b in zip(soc_path[:-1], soc_path[1:]):
        dE = (b - a) * bp.E_nom
        for j in range(len(c)):
            if dE > 0:
                x = min(dE, cap - e[j]); e[j] += x; dE -= x
            elif dE < 0:
                x = min(-dE, e[j]); e[j] -= x; dE += x; cost += c[j] * x
    return float(cost)


def linear_cost_transition(s, s_next, bp: BatteryParams = DEFAULT):
    """Linear throughput cost of a state transition (internal discharge energy only)."""
    s = np.asarray(s, dtype=float)
    s_next = np.asarray(s_next, dtype=float)
    e_dis = np.maximum(s - s_next, 0.0) * bp.E_nom
    return linear_cost_per_mwh(bp) * e_dis
