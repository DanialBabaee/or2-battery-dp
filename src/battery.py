"""Nonlinear battery model: internal-resistance ECM (battery side) + power-dependent converter efficiency.

Chain (discharge):  internal power p_int --(ECM losses)--> DC power p_dc --(converter)--> AC power p_ac
Chain (charge):     AC power p_ac --(converter)--> DC power p_dc --(ECM losses)--> internal power p_int

p_int is the rate of change of stored (chemical) energy: e_{t+1} = e_t - p_int * dt.
All functions are vectorised with numpy.
"""
import numpy as np
from .config import BatteryParams, DEFAULT


# ---------------------------------------------------------------- ECM (battery side)
def ocv_pu(s, bp: BatteryParams = DEFAULT):
    """Open-circuit voltage relative to its mid-SOC value, u(s) (Eq. 3)."""
    return 1.0 + bp.kappa_u * (np.asarray(s) - 0.5)


def r_coef(s, discharging, bp: BatteryParams = DEFAULT):
    """Loss coefficient r(s) [1/MW] (Eq. 3); the resistive loss is r(s) * p_int^2 / u(s)^2 (Eq. 4)."""
    s = np.asarray(s, dtype=float)
    shape = 1.0 + bp.kappa_r * ((s - 0.5) / 0.4) ** 2
    r0 = np.where(discharging, bp.r_d0, bp.r_c0)
    return r0 * shape


def dc_from_internal(p_int, s_mid, bp: BatteryParams = DEFAULT):
    """DC terminal power from internal power (Eq. 4): p_dc = p_int - r(s) p_int^2 / u(s)^2."""
    p_int = np.asarray(p_int, dtype=float)
    k = r_coef(s_mid, p_int > 0, bp) / ocv_pu(s_mid, bp) ** 2
    return p_int - k * p_int ** 2


def internal_from_dc(p_dc, s_mid, bp: BatteryParams = DEFAULT):
    """Inverse of dc_from_internal: root of k p^2 - p + p_dc = 0 closest to p_dc."""
    p_dc = np.asarray(p_dc, dtype=float)
    k = r_coef(s_mid, p_dc > 0, bp) / ocv_pu(s_mid, bp) ** 2
    disc = np.maximum(1.0 - 4.0 * k * p_dc, 0.0)
    return (1.0 - np.sqrt(disc)) / (2.0 * k)


# ---------------------------------------------------------------- converter (PCS)
def eta_pcs(x, bp: BatteryParams = DEFAULT):
    """Converter efficiency eta(x), x = |p_ac|/P_max (Eq. 5; Grimaldi et al., 2024, Eq. 29)."""
    x = np.maximum(np.asarray(x, dtype=float), 1e-9)
    return bp.a1 * x / (bp.a2 + x) + bp.a3 * x + bp.a4


def _bisect(f, target, lo, hi, iters=60):
    lo = np.full_like(target, lo, dtype=float)
    hi = np.full_like(target, hi, dtype=float)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        go_up = f(mid) < target
        lo = np.where(go_up, mid, lo)
        hi = np.where(go_up, hi, mid)
    return 0.5 * (lo + hi)


def ac_from_dc(p_dc, bp: BatteryParams = DEFAULT):
    """AC power from DC power (Eq. 5). Discharge: p_ac = p_dc * eta(x); charge: |p_dc| = |p_ac| * eta(x)."""
    p_dc = np.atleast_1d(np.asarray(p_dc, dtype=float))
    P = bp.P_max
    out = np.zeros_like(p_dc)
    d = p_dc > 1e-12
    c = p_dc < -1e-12
    if d.any():   # solve x / eta(x) = p_dc / P  for x = p_ac / P
        tgt = p_dc[d] / P
        x = _bisect(lambda z: z / eta_pcs(z, bp), tgt, 0.0, 4.0)
        out[d] = x * P
    if c.any():   # solve x * eta(x) = |p_dc| / P  for x = |p_ac| / P
        tgt = -p_dc[c] / P
        x = _bisect(lambda z: z * eta_pcs(z, bp), tgt, 0.0, 4.0)
        out[c] = -x * P
    return out


def dc_from_ac(p_ac, bp: BatteryParams = DEFAULT):
    """DC power from AC power (explicit, inverse of ac_from_dc)."""
    p_ac = np.atleast_1d(np.asarray(p_ac, dtype=float))
    eta = eta_pcs(np.abs(p_ac) / bp.P_max, bp)
    return np.where(p_ac > 0, p_ac / eta, np.where(p_ac < 0, p_ac * eta, 0.0))


# ---------------------------------------------------------------- state-to-state transitions
def ac_power_for_transition(s, s_next, bp: BatteryParams = DEFAULT):
    """AC power needed to move SOC from s to s_next in one step (nonlinear model).

    Uses mid-step SOC for the ECM (the same convention as the simulator).
    Returns p_ac (MW, + = discharge); NaN where the transition is infeasible (|p_ac| > P_max).
    """
    s = np.asarray(s, dtype=float)
    s_next = np.asarray(s_next, dtype=float)
    s, s_next = np.broadcast_arrays(s, s_next)
    p_int = -(s_next - s) * bp.E_nom / bp.dt
    s_mid = 0.5 * (s + s_next)
    p_dc = dc_from_internal(p_int, s_mid, bp)
    # discharging more than the ECM can deliver (p_dc decreasing in p_int) is infeasible
    k = r_coef(s_mid, p_int > 0, bp) / ocv_pu(s_mid, bp) ** 2
    ok_ecm = ~((p_int > 0) & (p_int > 1.0 / (2.0 * k)))
    p_ac = ac_from_dc(p_dc.ravel(), bp).reshape(p_dc.shape)
    feas = ok_ecm & (np.abs(p_ac) <= bp.P_max + 1e-9)
    return np.where(feas, p_ac, np.nan)


def lin_efficiencies(bp: BatteryParams = DEFAULT):
    """Constant one-way efficiencies (eta_c, eta_d) of the linear models.

    Base case: the nonlinear model at rated power and SOC 0.5 (nameplate). If bp.lin_round_trip is set,
    both one-way efficiencies are the square root of that round-trip value (E5).
    """
    if bp.lin_round_trip is not None:
        return float(np.sqrt(bp.lin_round_trip)), float(np.sqrt(bp.lin_round_trip))
    s = 0.5
    # discharge at rated AC power
    p_dc_d = dc_from_ac(np.array([bp.P_max]), bp)
    p_int_d = internal_from_dc(p_dc_d, s, bp)
    eta_d = float(bp.P_max / p_int_d[0])
    # charge at rated AC power
    p_dc_c = dc_from_ac(np.array([-bp.P_max]), bp)
    p_int_c = internal_from_dc(p_dc_c, s, bp)
    eta_c = float(-p_int_c[0] / bp.P_max)
    return eta_c, eta_d


# ---------------------------------------------------------------- simulator ("true" model)
def simulate_ac_schedule(p_ac_plan, bp: BatteryParams = DEFAULT, s_init=None, n_fix=6):
    """Replay an AC power schedule on the nonlinear battery (evaluation protocol, Section 3.5).

    Returns the realised SOC path and realised AC power.

    The battery management system curtails power when an SOC limit would be violated
    (the realised AC power is recomputed for the curtailed step).
    """
    p_ac_plan = np.asarray(p_ac_plan, dtype=float)
    T = len(p_ac_plan)
    s = np.empty(T + 1)
    s[0] = bp.s0 if s_init is None else s_init
    p_real = np.zeros(T)
    for t in range(T):
        p_dc = dc_from_ac(np.array([p_ac_plan[t]]), bp)[0]
        s_mid = s[t]
        for _ in range(n_fix):                      # fixed point on mid-step SOC
            p_int = internal_from_dc(p_dc, s_mid, bp)
            s_new = s[t] - p_int * bp.dt / bp.E_nom
            s_mid = 0.5 * (s[t] + s_new)
        if s_new > bp.s_max + 1e-12 or s_new < bp.s_min - 1e-12:
            s_new = min(max(s_new, bp.s_min), bp.s_max)   # BMS curtailment
            p_real[t] = float(ac_power_for_transition(s[t], s_new, bp))
        else:
            p_real[t] = p_ac_plan[t]
        s[t + 1] = s_new
    return s, p_real
