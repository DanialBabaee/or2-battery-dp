"""Model parameters (single source of truth for code and Table 5 of the paper).

Units: energy MWh, power MW, time h, money EUR, prices EUR/MWh.
Sign convention: AC power p > 0 = discharge (sell), p < 0 = charge (buy).
"""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class BatteryParams:
    # --- system size (Grimaldi et al., 2024; Humiston et al., 2026) ---
    E_nom: float = 2.0          # nominal energy capacity [MWh]
    P_max: float = 1.0          # AC power rating, charge and discharge [MW]
    s_min: float = 0.10         # minimum SOC [-]
    s_max: float = 0.90         # maximum SOC [-]
    s0: float = 0.50            # SOC at the start and end of every day [-]
    dt: float = 1.0             # time step [h]

    # --- battery (DC) losses: internal-resistance equivalent circuit ---
    # Cell values from Hesse et al. (2019), LFP cell: R_ch = 46.66 mOhm, R_dch = 50.29 mOhm,
    # U_OCV = 3.3 V, Q = 3 Ah. Loss fraction per C-rate = R*Q/U -> 0.0424 (ch), 0.0457 (dch).
    # Expressed per MW of internal power for a 2 MWh pack: r = (R*Q/U)/E_nom  [1/MW].
    r_c0: float = 0.0424 / 2.0  # charge loss coefficient at mid-SOC [1/MW]
    r_d0: float = 0.0457 / 2.0  # discharge loss coefficient at mid-SOC [1/MW]
    # Efficiency falls with C-rate, as in Maly & Kwan 1995, Cao et al. 2020 and Lee et al. 2025. It is highest near
    # 50% SOC and lower towards both SOC limits. The symmetric SOC term is a simplification of this study, and both
    # magnitudes are assumptions (sensitivity E3).
    kappa_u: float = 0.10       # relative OCV slope over SOC, u(s) = 1 + kappa_u (s - 0.5)
    kappa_r: float = 0.50       # resistance increase at the SOC window edges, r(s) = r0 (1 + kappa_r ((s-0.5)/0.4)^2)

    # --- power conversion system: power-dependent efficiency (Grimaldi et al., 2024, Eq. 29) ---
    a1: float = 0.5992
    a2: float = 0.02324
    a3: float = -0.1041
    a4: float = 0.4424

    # --- degradation: cycle-depth stress function Phi(d) = d^k_p / N_100 (fraction of life per full cycle) ---
    # Wohler-type power law: exponent 1/m with m = 0.4926 (Schade & Egging-Bratseth, 2024; Xu et al., 2018b).
    # Both sources fitted the exponent to NMC cells; it is applied here to an LFP system as an assumption (E3).
    # Special case (c = 0) of N(d) = a d^b e^{c d} used by Ali et al. (2025).
    k_p: float = 2.03
    N_100: float = 3000.0       # full cycles to end of life (80% SOH) at 100% depth: assumption, varied in E3.
                                # Xu et al. (2018b) use Phi(d) = 5.24e-4 d^2.03, i.e. N_100 = 1908 (E3 case).
    R_rep: float = 200_000.0    # replacement cost [EUR/MWh] = 200 EUR/kWh x 10^3 kWh/MWh (Schade 2024: 150; Hesse 2019: 250-500)

    # --- linear models used by the MILP baselines (B2, B4) and linear DP (B3) ---
    # constant round-trip efficiency; None = nameplate (nonlinear model at rated power, mid-SOC). E5 varies it.
    lin_round_trip: float | None = None
    lin_deg_ref_depth: float = 0.80   # reference depth for the throughput cost (full usable window). E5 varies it.
    n_segments: int = 16              # cycle-depth segments of the piecewise-linear MILP (B4; Xu et al., 2018b)

    def with_(self, **kw):
        return replace(self, **kw)


DEFAULT = BatteryParams()


@dataclass(frozen=True)
class GridParams:
    ds: float = 0.01            # SOC grid step for DP (1% = 20 kWh)


DEFAULT_GRID = GridParams()
