"""
Generate the 2D reflecting-wall shock test decks in input_decks/.

    python make_test_decks.py            # write every case
    python make_test_decks.py smoke_test # write one case

Every case shares the same upstream plasma (PHYSICS below) and differs only in
the magnetic-field geometry, so they are directly comparable. To make your own
run, copy one of the entries in CASES, change what you want, and re-run.
All lengths are in ion inertial lengths d_i = c/omega_pi and times in 1/omega_ci;
shock_deck.py converts everything to OSIRIS units.
"""

import sys
from pathlib import Path

from shock_deck import write_shock_input_deck

OUT_DIR = Path(__file__).parent / "input_decks"

# Upstream plasma shared by all cases.
PHYSICS = dict(
    mass_ratio=25,          # m_i / m_e (reduced so 2D runs are affordable)
    v_alfven_over_c=0.05,   # sets B: omega_ce/omega_pe = (v_A/c) sqrt(m_i/m_e) = 0.25
    mach_alfven=6.0,        # injection speed ufl = M_A v_A = 0.3 c (wall frame)
    beta_e=0.5,             # electron beta -> vth_e = 0.125 c
    temp_ratio=1.0,         # Ti / Te
)

# Production-sized box: ~60 d_i x 10 d_i, 20 ion gyro-times.
# The shock moves away from the wall at ~ufl/3, so it travels ~40 d_i by t_max.
PRODUCTION = dict(
    ndim=2,
    x1_max_di=60.0,
    x2_max_di=10.0,
    t_max_wci=20.0,
    dx=0.125,               # = electron Debye length
    ppc=4,                  # 4 x 4 = 16 particles per cell per species
    n_dumps=200,
    n_nodes_x1=8,           # 8 MPI ranks along the shock normal
    n_nodes_x2=2,           # x 2 transverse = 16 ranks total
)

CASES = {
    # Tiny version of perp_inplane: runs in a few minutes on a laptop (2 MPI
    # ranks). Use it to check that your OSIRIS build and the run script work
    # and that a shock starts to form off the wall.
    "smoke_test": dict(
        **PHYSICS,
        theta_deg=90.0,
        b_in_plane=True,
        ndim=2,
        x1_max_di=15.0,
        x2_max_di=2.0,
        t_max_wci=4.0,
        dx=0.125,
        ppc=2,
        n_dumps=20,
        n_nodes_x1=2,
        n_nodes_x2=1,
        enable_restart=False,
    ),
    # Perpendicular shock, B along x2 (in the simulation plane).
    "perp_inplane": dict(**PHYSICS, **PRODUCTION, theta_deg=90.0, b_in_plane=True),
    # Perpendicular shock, B along x3 (out of the simulation plane).
    "perp_outofplane": dict(**PHYSICS, **PRODUCTION, theta_deg=90.0, b_in_plane=False),
    # Oblique shock, theta_Bn = 45 deg, B in the x1-x2 plane.
    "oblique_45": dict(**PHYSICS, **PRODUCTION, theta_deg=45.0, b_in_plane=True),
}


def main(names):
    unknown = [n for n in names if n not in CASES]
    if unknown:
        sys.exit(f"Unknown case(s) {unknown}. Choose from {list(CASES)}")
    for name in names or CASES:
        write_shock_input_deck(OUT_DIR / f"{name}.2d", **CASES[name])
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
