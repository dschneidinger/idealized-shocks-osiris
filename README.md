# 2D reflecting-wall shocks in OSIRIS

Tools to set up, run, and take a first look at 2D collisionless shock simulations
in [OSIRIS](https://github.com/osiris-code/osiris) using the reflecting-wall
(injection) method.

## Setup

Plasma is injected at the right boundary (`x1 = x1_max`) and flows in `-x1` at
speed `ufl`. It reflects off a wall at `x1 = 0`. The reflected plasma piles up
against the incoming flow and launches a shock that moves away from the wall in
`+x1`. `x2` is periodic. The upstream B field and its motional field
`E = -v x B` are applied as uniform, static external fields.

```
   x2 (periodic)
   ^
   |  wall |  downstream  ->shock->     upstream      <- injection
   |       |  (at rest)        |     <-- ufl, B0         (cathode)
   +-------+-------------------+------------------------------> x1
          x1=0                                          x1_max
```

The simulation runs in the wall (downstream) frame. **`mach_alfven` is
`ufl / v_A` in this frame.** The shock moves away from the wall at about
`ufl/(r-1)`, so the Mach number in the shock frame is about `r/(r-1)` times
larger (about 4/3 for compression ratio `r = 4`).

## Files

| File | What it does |
| --- | --- |
| `shock_deck.py` | Converts dimensionless physics (M_A, beta_e, Ti/Te, theta_Bn, m_i/m_e, v_A/c) to OSIRIS units and writes a complete input deck. The docstrings explain the normalization. |
| `make_test_decks.py` | Defines the test cases and writes them to `input_decks/`. **Start here when you make your own runs.** |
| `input_decks/` | The generated decks, ready to run. |
| `run_osiris.sh` | Runs a deck in its own directory `runs/<deck name>/`, with the MPI rank count read from the deck. Can also restart a run or run it in the background. |
| `plot_shock.py` | Makes a quick-look figure of a finished run: x1–t stack plots, final 2D snapshots, and ion phase space. |
| `movie_maker_CLI.py` | Optional. An interactive tool that turns any diagnostic into an mp4. Needs [pyVisOS](https://github.com/UCLA-Plasma-Simulation-Group/pyVisOS) (`osh5io`, `osh5vis`) and `ffmpeg`. |

## Test cases

All cases share the same upstream plasma, so they can be compared directly:
m_i/m_e = 25, v_A/c = 0.05, M_A = 6 (ufl = 0.3c), beta_e = 0.5, Ti/Te = 1.

| Deck | Field geometry | Box | Time | Grid / MPI ranks |
| --- | --- | --- | --- | --- |
| `smoke_test.2d` | perpendicular, B along x2 | 15 × 2 d_i | 4 / ω_ci | 600 × 80, 2 ranks |
| `perp_inplane.2d` | perpendicular, B along x2 (in plane) | 60 × 10 d_i | 20 / ω_ci | 2400 × 400, 16 ranks |
| `perp_outofplane.2d` | perpendicular, B along x3 (out of plane) | 60 × 10 d_i | 20 / ω_ci | 2400 × 400, 16 ranks |
| `oblique_45.2d` | θ_Bn = 45°, B in the x1–x2 plane | 60 × 10 d_i | 20 / ω_ci | 2400 × 400, 16 ranks |

`smoke_test` takes about 1.5 minutes on 2 cores of a laptop. By the end, the
shock has formed about 8 d_i from the wall, and reflected ions are visible in
the phase-space panel. The production decks have about 25× the cells, 8× the
particles per cell, and 5× the time steps of the smoke test. Expect a few
hours on 16 cores.

## Quick start

```bash
pip install -r requirements.txt            # numpy, h5py, matplotlib
python make_test_decks.py                  # (re)generate input_decks/
export OSIRIS_BIN=/path/to/osiris/bin      # must contain osiris-2D.e
./run_osiris.sh input_decks/smoke_test.2d  # output in runs/smoke_test/
python plot_shock.py runs/smoke_test       # writes runs/smoke_test/quicklook.png
```

Run a production deck in the background, then restart it from its checkpoints
if it hits a wall-clock limit:

```bash
./run_osiris.sh -b input_decks/perp_inplane.2d
./run_osiris.sh -r input_decks/perp_inplane.2d
```

The production decks write restart files every 3500 s of wall time. On a
cluster, call `run_osiris.sh` from your batch script (set `MPIRUN=srun` if
needed), or run `mpirun -n 16 osiris-2D.e input_file.txt` yourself inside the
run directory.

## Making your own runs

Edit `CASES` in `make_test_decks.py`, or call the deck writer directly:

```python
from shock_deck import write_shock_input_deck

write_shock_input_deck(
    "input_decks/my_run.2d",
    beta_e=0.5, temp_ratio=1.0, mach_alfven=8.0, v_alfven_over_c=0.04,
    theta_deg=75.0, mass_ratio=50,
    ndim=2, x1_max_di=80, x2_max_di=10, t_max_wci=25,
    dx=0.1, ppc=4, n_nodes_x1=8, n_nodes_x2=2,
)
```

The writer prints a summary in both dimensionless and OSIRIS units, and warns
you when:

- `vth_e` or `ufl` is close to relativistic
- the cell is larger than the Debye length
- the time step breaks the CFL condition

Rules of thumb:

- **`dx` ≈ Debye length** (`vth_e`, printed in the summary). Quadratic particle
  shapes tolerate a cell a bit larger than this.
- **Box length.** The shock travels about `ufl/3 · t_max`. Make `x1_max_di`
  about 1.5× that distance, so the shock never reaches the injection boundary.
- **Transverse size.** `x2_max_di` must be large enough to resolve the ripples
  and instabilities you are interested in. 10 d_i is a minimal choice.
- **MPI ranks.** The total is `n_nodes_x1 × n_nodes_x2`. Most of the particles
  end up downstream near the wall, so splitting in x1 balances load poorly over
  long runs. Keep the domains reasonably large.
- **`ppc`** is particles per cell per dimension, per species. In 2D, `ppc = 4`
  gives 16 per cell per species.
- **GPU.** Set `algorithm="cuda"` for a GPU build. Old notes in this repository
  said cathodes did not work with the CUDA algorithm, so test that first.

## Output

`plot_shock.py` reads the `MS/` directory OSIRIS writes into each run directory:

| Directory | Contents |
| --- | --- |
| `MS/FLD/part_{e,b}{1,2,3}` | Total fields, including the external upstream fields |
| `MS/DENSITY/{electrons,ions}/charge` | Charge density (n0 = 1 upstream) |
| `MS/UDIST/*/ufl1` | Fluid velocity along x1 |
| `MS/PHA/{p1x1,p2x1,p1x2,p2x2}/{electrons,ions}` | Phase spaces |
| `MS/HIST` | Field and particle energy histories |

Units: lengths in c/ω_pe, time in 1/ω_pe, B in m_e c ω_pe / e. Divide by
d_i = √(m_i/m_e) and by ω_ci = (v_A/c)/√(m_i/m_e) to get ion units.

## Known caveats

- **The wall uses `"reflecting"` EM boundaries, which OSIRIS treats as a perfect
  magnetic conductor.** The external upstream fields stay on everywhere,
  including downstream. Expect a thin boundary layer at `x1 = 0` where the
  fields do not match the ideal downstream state.
- **The box does not start fully filled.** The cathode's negative `t_start`
  pre-fills the box at t = 0, except for a gap of about 0.5 d_i at the wall that
  closes within a fraction of an ion gyro-period.
