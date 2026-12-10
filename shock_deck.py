"""
OSIRIS shock input deck generator.

Converts dimensionless physical parameters to a complete OSIRIS input deck
for a cathode-injected, reflecting-wall collisionless shock in 1D or 2D.

Normalization (OSIRIS units)
----------------------------
  time       : 1 / omega_pe
  length     : c / omega_pe
  velocity   : c
  B field    : m_e c omega_pe / e   =>  omega_ce = B_osiris * omega_pe

Setup
-----
  - Perfect-conductor (reflecting) wall at x1 = 0.
  - Two cathodes inject plasma continuously from x1 = x1_max in the -x1 direction.
  - Shock forms as specularly-reflected ions drive into the incoming upstream.
  - x2 direction is periodic (2D only).
  - B lies in the x1-x2 plane by default (b_in_plane=True); set b_in_plane=False
    for B_perp in the out-of-plane (x3) direction.
"""

import numpy as np
from pathlib import Path


# ---------------------------------------------------------------------------
# Physics → OSIRIS parameter conversion
# ---------------------------------------------------------------------------

def compute_osiris_params(
    *,
    beta_e: float,
    temp_ratio: float,
    mach_alfven: float,
    v_alfven_over_c: float,
    theta_deg: float,
    mass_ratio: float,
) -> dict:
    """
    Map dimensionless physical parameters to OSIRIS normalized units.

    Parameters
    ----------
    beta_e          : Physical electron plasma beta = 2 mu_0 n kT_e / B^2
    temp_ratio      : Ti / Te
    mach_alfven     : M_A = ufl / v_A, the upstream flow speed in the WALL
                      (simulation / downstream) frame. The shock-frame Mach
                      number is larger by ~ r/(r-1) (about 4/3 for r = 4).
    v_alfven_over_c : v_A / c  (magnetization; sets all velocity scales)
    theta_deg       : Angle between shock normal (x1) and B field, in degrees
    mass_ratio      : m_i / m_e  (reduced from 1836 for computational tractability)

    Returns
    -------
    dict with keys:
        B, B_par, B_perp  : OSIRIS magnetic field (omega_ce / omega_pe units)
        vth_e, vth_i      : thermal velocities (units of c)
        ufl               : upstream injection speed (units of c)
        rqm_e, rqm_i      : OSIRIS charge-to-mass ratios
        omega_ci          : ion cyclotron frequency in units of omega_pe
        beta_i, beta_total, mach_ms : derived quantities for verification

    Derivations
    -----------
    B_osiris = v_A/c * sqrt(mi/me)
        from v_A/c = omega_ci/omega_pi = omega_ce / (omega_pe * sqrt(mi/me))

    beta_e = 2 vth_e^2 / B_osiris^2   in OSIRIS units
        (same as 2 mu_0 n kT_e / B^2 after normalizing with m_e c^2 omega_pe^2 / e^2)
        => vth_e = sqrt(beta_e / 2) * B_osiris

    vth_i = vth_e * sqrt(Ti/Te) / sqrt(mi/me)
          = sqrt(beta_e * Ti/Te / 2) * v_A/c

    ufl = M_A * v_A/c
        injection speed in the wall frame. The shock moves away from the wall
        at ~ ufl/(r-1), so the shock-frame inflow speed is ~ ufl * r/(r-1).
    """
    theta_rad = np.deg2rad(theta_deg)

    B      = v_alfven_over_c * np.sqrt(mass_ratio)  # omega_ce / omega_pe
    # round() removes ~1e-17 residue, e.g. cos(90 deg)
    B_par  = round(B * np.cos(theta_rad), 12)
    B_perp = round(B * np.sin(theta_rad), 12)

    vth_e = np.sqrt(beta_e / 2.0) * B
    vth_i = np.sqrt(beta_e * temp_ratio / 2.0) * v_alfven_over_c

    ufl = mach_alfven * v_alfven_over_c

    omega_ci = v_alfven_over_c / np.sqrt(mass_ratio)  # in units of omega_pe

    beta_i   = beta_e * temp_ratio
    beta_tot = beta_e + beta_i

    # Fast magnetosonic Mach number (approximate, assumes theta ~ 90 deg)
    gamma_ad = 5.0 / 3.0
    cs  = np.sqrt(gamma_ad * beta_tot / 2.0) * v_alfven_over_c
    v_ms = np.sqrt(v_alfven_over_c**2 + cs**2)
    mach_ms = ufl / v_ms

    return dict(
        B=B, B_par=B_par, B_perp=B_perp,
        vth_e=vth_e, vth_i=vth_i, ufl=ufl,
        rqm_e=-1.0, rqm_i=mass_ratio,
        omega_ci=omega_ci,
        v_alfven=v_alfven_over_c,
        beta_e=beta_e, beta_i=beta_i, beta_total=beta_tot,
        mach_alfven=mach_alfven, mach_ms=mach_ms,
        theta_deg=theta_deg, mass_ratio=mass_ratio,
    )


# ---------------------------------------------------------------------------
# Deck writer
# ---------------------------------------------------------------------------

def write_shock_input_deck(
    filepath: str | Path,
    # ---- Physics (dimensionless) ----
    beta_e: float,
    temp_ratio: float,
    mach_alfven: float,
    v_alfven_over_c: float,
    theta_deg: float,
    mass_ratio: float,
    # ---- Geometry ----
    ndim: int = 1,
    x1_max_di: float = 500.0,
    x2_max_di: float = 50.0,
    t_max_wci: float = 100.0,
    # ---- Numerical resolution ----
    dx: float = 0.1,
    ppc: int = 4,
    n_dumps: int = 200,
    interpolation: str = "quadratic",
    # ---- Parallelization ----
    n_nodes_x1: int = 1,
    n_nodes_x2: int = 1,
    n_threads: int = 1,
    # ---- Algorithm ----
    algorithm: str = "standard",
    # ---- B orientation (2D only) ----
    b_in_plane: bool = True,
    # ---- Current smoothing ----
    smooth_type: str = "none",
    # ---- Checkpoint restarts ----
    enable_restart: bool = True,
    restart_interval_s: int = 3500,
) -> dict:
    """
    Write a complete OSIRIS input deck for a reflecting-wall shock simulation.

    Required physics parameters
    ---------------------------
    beta_e          : Physical electron beta = 2 mu_0 n kT_e / B^2
    temp_ratio      : Ti / Te
    mach_alfven     : M_A = ufl / v_A  (wall-frame / injection Mach number)
    v_alfven_over_c : v_A / c  (magnetization; choose so all velocities << c)
    theta_deg       : Angle between shock normal (x1) and B, in degrees
    mass_ratio      : m_i / m_e  (reduced mass ratio; physical value is 1836)

    Geometry parameters
    -------------------
    ndim      : 1 or 2
    x1_max_di : Box length along shock normal in ion inertial lengths (c/omega_pi)
    x2_max_di : Transverse box length in ion inertial lengths (2D only)
    t_max_wci : Total simulation time in 1/omega_ci

    Resolution parameters
    ---------------------
    dx            : Cell size in c/omega_pe  (should resolve Debye length: dx < vth_e)
    ppc           : Particles per cell per species per dimension
    n_dumps       : Total number of data output dumps
    interpolation : Particle shape ("linear", "quadratic", "cubic")

    Parallelization
    ---------------
    n_nodes_x1 : MPI domains in x1
    n_nodes_x2 : MPI domains in x2 (2D only; total nodes = n_nodes_x1 * n_nodes_x2)
    n_threads  : OpenMP threads per MPI rank

    Other options
    -------------
    algorithm         : OSIRIS algorithm: "standard" (CPU) or "cuda" (GPU build)
    b_in_plane        : (2D only) if True, B_perp is in x2; if False, B_perp is in x3
    smooth_type       : Current smoothing type ("none", "binomial", "compensated")
    enable_restart    : Write periodic restart dumps
    restart_interval_s: Seconds between restart dumps (for HPC wall-clock limits)

    Returns
    -------
    dict of derived OSIRIS parameters (for verification / further processing)
    """
    filepath = Path(filepath)
    if ndim not in (1, 2):
        raise ValueError(f"ndim must be 1 or 2, got {ndim}")

    # ---- Derive OSIRIS parameters ----
    p = compute_osiris_params(
        beta_e=beta_e,
        temp_ratio=temp_ratio,
        mach_alfven=mach_alfven,
        v_alfven_over_c=v_alfven_over_c,
        theta_deg=theta_deg,
        mass_ratio=mass_ratio,
    )

    # ---- Unit conversions ----
    # Ion inertial length: d_i = c/omega_pi = (c/omega_pe) * sqrt(mi/me)
    di = np.sqrt(mass_ratio)           # in units of c/omega_pe

    x1_max = x1_max_di * di            # box x1 length in c/omega_pe
    x2_max = x2_max_di * di if ndim == 2 else None

    # omega_ci in units of omega_pe: omega_ci = v_A/c / sqrt(mi/me)
    # t_max in 1/omega_pe: t_max = t_max_wci / omega_ci
    t_max = t_max_wci / p["omega_ci"]

    # ---- Grid ----
    nx1 = int(x1_max / dx)
    nx2 = int(x2_max / dx) if ndim == 2 else None

    # CFL-stable time step
    dt = 0.95 * dx if ndim == 1 else 0.95 * dx / np.sqrt(2.0)

    n_steps = int(t_max / dt)
    ndump   = max(1, n_steps // n_dumps)

    # Cathode pre-fill: start injection early enough to fill the box before t=0
    t_start = -x1_max / p["ufl"]

    # ---- Memory: initial particle buffer per species, PER MPI RANK ----
    # Downstream compression ~4 for a strong shock; cathode adds continuously.
    # OSIRIS grows buffers on demand, so this only needs to be a sensible start.
    compression_safety = 6
    if ndim == 1:
        num_par_max = nx1 * ppc * compression_safety
    else:
        num_par_max = nx1 * nx2 * ppc * ppc * compression_safety
    num_par_max = num_par_max // (n_nodes_x1 * n_nodes_x2) + 1

    # ---- E and B field from frozen-in condition E = -v x B ----
    # Upstream plasma flows at v = (-ufl, 0, 0).
    # E = -v x B = (ufl, 0, 0) x B
    ufl    = p["ufl"]
    B_par  = p["B_par"]
    B_perp = p["B_perp"]

    if b_in_plane:
        # B = (B_par, B_perp, 0)  →  E = (0, 0, ufl * B_perp)
        B1, B2, B3 = B_par, B_perp, 0.0
        E1, E2, E3 = 0.0, 0.0, ufl * B_perp
    else:
        # B = (B_par, 0, B_perp)  →  E = (0, -ufl * B_perp, 0)
        B1, B2, B3 = B_par, 0.0, B_perp
        E1, E2, E3 = 0.0, -ufl * B_perp, 0.0

    # ---- Phase space bounds for diagnostics ----
    # Capture upstream beam, reflected beam (~2*ufl), and thermal spread.
    vth_e = p["vth_e"]
    vth_i = p["vth_i"]
    e_spread = max(ufl, 4 * vth_e)
    i_spread = max(2.5 * ufl, 5 * vth_i)  # wider to capture reflected-ion beam
    p1_min_e, p1_max_e = -e_spread, e_spread
    p2_max_e = 4 * vth_e
    p1_min_i, p1_max_i = -i_spread, i_spread
    p2_max_i = max(ufl, 4 * vth_i)

    nx_ps = min(2048, nx1)
    ny_ps = min(1024, nx2) if ndim == 2 else None

    # ---- Print summary and checks ----
    _print_summary(p, nx1, nx2, dt, t_max, ndump, dx, ppc, ndim, x1_max, x2_max, filepath)
    _print_checks(p, dx, dt)

    # ---- Build and write the deck ----
    deck = _build_deck(
        ndim=ndim, algorithm=algorithm,
        n_nodes_x1=n_nodes_x1, n_nodes_x2=n_nodes_x2, n_threads=n_threads,
        nx1=nx1, nx2=nx2,
        dt=dt, ndump=ndump, t_max=t_max,
        x1_max=x1_max, x2_max=x2_max,
        B1=B1, B2=B2, B3=B3, E1=E1, E2=E2, E3=E3,
        interpolation=interpolation,
        ppc=ppc, num_par_max=num_par_max,
        vth_e=vth_e, vth_i=vth_i, ufl=ufl,
        rqm_i=p["rqm_i"],
        t_start=t_start,
        p1_min_e=p1_min_e, p1_max_e=p1_max_e, p2_max_e=p2_max_e,
        p1_min_i=p1_min_i, p1_max_i=p1_max_i, p2_max_i=p2_max_i,
        nx_ps=nx_ps, ny_ps=ny_ps,
        smooth_type=smooth_type,
        enable_restart=enable_restart, restart_interval_s=restart_interval_s,
        # physics params for header comment
        beta_e=beta_e, temp_ratio=temp_ratio, mach_alfven=mach_alfven,
        v_alfven_over_c=v_alfven_over_c, theta_deg=theta_deg, mass_ratio=mass_ratio,
        x1_max_di=x1_max_di, x2_max_di=x2_max_di, t_max_wci=t_max_wci,
        dx_input=dx, ppc_input=ppc, b_in_plane=b_in_plane,
    )

    filepath.parent.mkdir(parents=True, exist_ok=True)
    filepath.write_text(deck)
    print(f"\nInput deck written to: {filepath}")
    return p


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _f(x: float, prec: int = 6) -> str:
    """Format a float for OSIRIS input."""
    return f"{x:.{prec}g}"


def _print_summary(p, nx1, nx2, dt, t_max, ndump, dx, ppc, ndim, x1_max, x2_max, filepath):
    print("=" * 65)
    print("OSIRIS SHOCK DECK SUMMARY")
    print("=" * 65)
    print(f"\n  Output: {filepath}")
    print(f"\n  --- Dimensionless physics ---")
    print(f"  beta_e         = {p['beta_e']:.4g}")
    print(f"  beta_i         = {p['beta_i']:.4g}")
    print(f"  Ti / Te        = {p['beta_i']/p['beta_e']:.4g}")
    print(f"  M_A            = {p['mach_alfven']:.4g}")
    print(f"  M_ms           = {p['mach_ms']:.4g}")
    print(f"  theta_Bn       = {p['theta_deg']:.4g} deg")
    print(f"  m_i / m_e      = {p['mass_ratio']:.4g}")
    print(f"\n  --- OSIRIS units (omega_pe = 1, c = 1) ---")
    print(f"  B_osiris       = {p['B']:.4g}   (= omega_ce/omega_pe)")
    print(f"  B_par          = {p['B_par']:.4g}")
    print(f"  B_perp         = {p['B_perp']:.4g}")
    print(f"  vth_e          = {p['vth_e']:.4g} c")
    print(f"  vth_i          = {p['vth_i']:.4g} c")
    print(f"  ufl            = {p['ufl']:.4g} c")
    print(f"  omega_ci       = {p['omega_ci']:.4g} omega_pe")
    print(f"\n  --- Grid ---")
    if ndim == 2:
        print(f"  nx1 x nx2      = {nx1} x {nx2}")
        print(f"  L_x1 x L_x2   = {x1_max:.1f} x {x2_max:.1f}  c/omega_pe")
    else:
        print(f"  nx1            = {nx1}")
        print(f"  L_x1           = {x1_max:.1f}  c/omega_pe")
    print(f"  dx             = {dx} c/omega_pe")
    print(f"  ppc            = {ppc}")
    print(f"  dt             = {dt:.4g} 1/omega_pe")
    print(f"  t_max          = {t_max:.1f} 1/omega_pe")
    print(f"  n_dumps        = {int(t_max/dt/ndump)}")
    print("=" * 65)


def _print_checks(p, dx, dt):
    warns = []
    if p["vth_e"] > 0.25:
        warns.append(f"  WARN  vth_e = {p['vth_e']:.3f} c — approaching relativistic regime")
    if p["ufl"] > 0.4:
        warns.append(f"  WARN  ufl   = {p['ufl']:.3f} c — upstream flow is mildly relativistic")
    if p["vth_e"] < dx:
        warns.append(f"  WARN  Debye length ({p['vth_e']:.4f}) < dx ({dx}) — grid too coarse")
    cfl = dt / dx
    if cfl > 1.0:
        warns.append(f"  WARN  CFL = {cfl:.2f} > 1 — time step violates CFL condition")
    if warns:
        print("\n  Physics/numerics warnings:")
        for w in warns:
            print(w)
    else:
        print("\n  All checks passed.")


def _dim(name: str, ndim: int, val1, val2=None) -> str:
    """Format a 1D or 2D OSIRIS array parameter."""
    if ndim == 1:
        return f"  {name} = {_f(val1)},"
    else:
        return f"  {name}(1:2) = {_f(val1)}, {_f(val2)},"


def _species_block(
    name: str, rqm: float, ppc: int, ndim: int,
    num_par_max: int, vth: float, ufl: float,
    x1_max: float, x2_max,
    p1_min: float, p1_max: float, p2_max: float,
    nx_ps: int, ny_ps,
    t_start: float,
) -> str:
    """Generate cathode + species + udist + spe_bound + diag_species blocks."""
    if ndim == 1:
        phasespaces = '"p1x1", "p2x1"'
        ps_xmin = f"  ps_xmin(1:1) = 0.0,"
        ps_xmax = f"  ps_xmax(1:1) = {_f(x1_max)},"
        ps_nx   = f"  ps_nx(1:1)   = {nx_ps},"
        num_par_x = f"  num_par_x = {ppc},"
    else:
        phasespaces = '"p1x1", "p2x1", "p1x2", "p2x2"'
        ps_xmin = f"  ps_xmin(1:2) = 0.0, 0.0,"
        ps_xmax = f"  ps_xmax(1:2) = {_f(x1_max)}, {_f(x2_max)},"
        ps_nx   = f"  ps_nx(1:2)   = {nx_ps}, {ny_ps},"
        num_par_x = f"  num_par_x(1:2) = {ppc}, {ppc},"

    return f"""
!----------cathode for {name}----------
cathode
{{
  dir    = 1,
  wall   = 2,
  t_start = {_f(t_start)},
  t_rise  = 3.0,
  t_flat  = 1.0d9,
  t_fall  = 3.0,
  density = 1.0,
}}

!----------{name}----------
species
{{
  name        = "{name}",
  num_par_max = {num_par_max},
  rqm         = {_f(rqm)},
{num_par_x}
}}

udist
{{
  uth(1:3) = {_f(vth)}, {_f(vth)}, {_f(vth)},
  ufl(1:3) = {_f(-ufl)}, 0.0, 0.0,
}}

spe_bound
{{
  type(1:2,1) = "reflecting", "open",
}}

diag_species
{{
  ndump_fac     = 1,
  reports       = "charge",
  rep_udist     = "ufl1",
  ndump_fac_ene = 1,
  ndump_fac_pha = 1,
  ndump_fac_raw = 0,

{ps_xmin}
{ps_xmax}
{ps_nx}
  ps_pmin(1:3) = {_f(p1_min)}, {_f(-p2_max)}, {_f(-p2_max)},
  ps_pmax(1:3) = {_f(p1_max)}, {_f(p2_max)},  {_f(p2_max)},
  ps_np(1:3)   = 1024, 512, 256,
  if_ps_p_auto(1:3) = .false., .false., .false.,

  phasespaces = {phasespaces},

  raw_fraction  = 1.0,
}}
"""


def _build_deck(
    ndim, algorithm,
    n_nodes_x1, n_nodes_x2, n_threads,
    nx1, nx2, dt, ndump, t_max,
    x1_max, x2_max,
    B1, B2, B3, E1, E2, E3,
    interpolation, ppc, num_par_max,
    vth_e, vth_i, ufl, rqm_i,
    t_start,
    p1_min_e, p1_max_e, p2_max_e,
    p1_min_i, p1_max_i, p2_max_i,
    nx_ps, ny_ps,
    smooth_type,
    enable_restart, restart_interval_s,
    # header params
    beta_e, temp_ratio, mach_alfven, v_alfven_over_c,
    theta_deg, mass_ratio, x1_max_di, x2_max_di, t_max_wci,
    dx_input, ppc_input, b_in_plane,
) -> str:

    # ---- node_conf, grid, space ----
    if ndim == 1:
        node_number  = f"  node_number = {n_nodes_x1},"
        if_periodic  = f"  if_periodic = .false.,"
        nx_p_line    = f"  nx_p = {nx1},"
        xmin_line    = f"  xmin = 0.0d0,"
        xmax_line    = f"  xmax = {_f(x1_max)},"
        emf_type     = f"  type(1:2,1) = \"reflecting\", \"open\","
    else:
        node_number  = f"  node_number(1:2) = {n_nodes_x1}, {n_nodes_x2},"
        if_periodic  = f"  if_periodic(1:2) = .false., .true.,"
        nx_p_line    = f"  nx_p(1:2) = {nx1}, {nx2},"
        xmin_line    = f"  xmin(1:2) = 0.0d0, 0.0d0,"
        xmax_line    = f"  xmax(1:2) = {_f(x1_max)}, {_f(x2_max)},"
        emf_type     = f"  type(1:2,1) = \"reflecting\", \"open\","

    restart_block = ""
    if enable_restart:
        restart_block = f"""
!----------restart information----------
restart
{{
  ndump_fac  = -1,
  ndump_time = {restart_interval_s},
  if_restart = .false.,
  if_remold  = .true.,
}}
"""

    b_orient_note = "x1-x2 plane (in-plane)" if b_in_plane else "x1-x3 plane (out-of-plane)"
    geom_note = f"!   ndim        = {ndim}" + (f"\n!   x2_max_di   = {x2_max_di}  c/omega_pi" if ndim == 2 else "")

    electrons = _species_block(
        "electrons", -1.0, ppc, ndim, num_par_max,
        vth_e, ufl, x1_max, x2_max,
        p1_min_e, p1_max_e, p2_max_e,
        nx_ps, ny_ps, t_start,
    )
    ions = _species_block(
        "ions", rqm_i, ppc, ndim, num_par_max,
        vth_i, ufl, x1_max, x2_max,
        p1_min_i, p1_max_i, p2_max_i,
        nx_ps, ny_ps, t_start,
    )

    smooth_block = ""
    if smooth_type != "none":
        smooth_block = f"""
!----------current smoothing----------
smooth
{{
  type = "{smooth_type}",
}}
"""

    return f"""\
! OSIRIS Input Deck — Reflecting-wall collisionless shock ({ndim}D)
! Generated by shock_deck.py
!
! Physics parameters (dimensionless):
!   beta_e         = {beta_e}     (2 mu_0 n kT_e / B^2)
!   Ti / Te        = {temp_ratio}
!   M_A            = {mach_alfven}
!   v_A / c        = {v_alfven_over_c}  (magnetization)
!   theta_Bn       = {theta_deg} deg
!   m_i / m_e      = {mass_ratio}
!
! Geometry:
!   x1_max_di      = {x1_max_di}  c/omega_pi  (shock-normal direction)
{geom_note}
!   t_max_wci      = {t_max_wci}  1/omega_ci
!
! Resolution:
!   dx             = {dx_input}  c/omega_pe
!   ppc            = {ppc_input}  per dim per species
!   B orientation  : {b_orient_note}
!
! Setup: wall at x1=0 (reflecting), cathodes inject at x1={_f(x1_max)} in -x1 dir.

!----------global simulation parameters----------
simulation
{{
  algorithm = "{algorithm}",
}}

!--------the node configuration for this simulation--------
node_conf
{{
{node_number}
{if_periodic}
  n_threads = {n_threads},
}}

!----------spatial grid----------
grid
{{
{nx_p_line}
}}

!----------time step and global data dump timestep number----------
time_step
{{
  dt    = {_f(dt)},
  ndump = {ndump},
}}
{restart_block}
!----------spatial limits of the simulation----------
space
{{
{xmin_line}
{xmax_line}
}}

!----------time limits----------
time
{{
  tmin = 0.0d0,
  tmax = {_f(t_max)},
}}

!----------electromagnetic field solver----------
el_mag_fld
{{
  ext_fld = "static",
  type_ext_b(1:3) = "uniform", "uniform", "uniform",
  ext_b0(1:3)     = {_f(B1)}, {_f(B2)}, {_f(B3)},
  type_ext_e(1:3) = "uniform", "uniform", "uniform",
  ext_e0(1:3)     = {_f(E1)}, {_f(E2)}, {_f(E3)},
}}

!----------EM field boundary conditions----------
emf_bound
{{
{emf_type}
}}

!----------EM field diagnostics----------
diag_emf
{{
  ndump_fac         = 1,
  ndump_fac_ene_int = 1,
  reports = "part_e1", "part_e2", "part_e3",
            "part_b1", "part_b2", "part_b3",
}}

!----------particle species----------
particles
{{
  num_cathode   = 2,
  num_species   = 0,
  interpolation = "{interpolation}",
}}
{electrons}{ions}{smooth_block}"""
