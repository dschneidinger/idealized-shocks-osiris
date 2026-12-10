"""
Quick-look plots for a reflecting-wall shock run.

    python plot_shock.py runs/smoke_test            # writes runs/smoke_test/quicklook.png
    python plot_shock.py runs/smoke_test -o out.png

Top row: x1-t stack plots of the x2-averaged ion density and |B| (normalized to
upstream). A shock shows up as a jump moving away from the wall at x1 = 0.
Bottom row, at the last dump: 2D ion density, 2D |B|, and ion p1-x1 phase space
(reflected ions appear as the positive-p1 beam ahead of the shock).

Lengths are in d_i = c/omega_pi and times in 1/omega_ci, using m_i/m_e and v_A/c
read from the header comment that shock_deck.py writes into the deck.
Needs numpy, h5py and matplotlib.
"""

import argparse
import re
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np


def read_header(run_dir):
    """Get m_i/m_e and v_A/c from the deck header written by shock_deck.py."""
    text = (run_dir / "input_file.txt").read_text()
    mass_ratio = float(re.search(r"m_i / m_e\s*=\s*([\d.eE+-]+)", text).group(1))
    v_alfven = float(re.search(r"v_A / c\s*=\s*([\d.eE+-]+)", text).group(1))
    return mass_ratio, v_alfven


def load(path):
    """Return (data, time, (x1min, x1max, x2min, x2max)) from one OSIRIS HDF5 file."""
    with h5py.File(path, "r") as f:
        name = [k for k in f if k not in ("AXIS", "SIMULATION")][0]
        data = f[name][()]
        time = f.attrs["TIME"][0]
        ax1, ax2 = f["AXIS/AXIS1"][()], f["AXIS/AXIS2"][()]
    return data, time, (ax1[0], ax1[1], ax2[0], ax2[1])


def files(run_dir, sub):
    found = sorted((run_dir / "MS" / sub).glob("*.h5"))
    if not found:
        raise FileNotFoundError(f"No output in {run_dir / 'MS' / sub}")
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="run directory (contains input_file.txt and MS/)")
    parser.add_argument("-o", "--output", type=Path, help="output image (default: <run_dir>/quicklook.png)")
    args = parser.parse_args()
    run_dir = args.run_dir

    mass_ratio, v_alfven = read_header(run_dir)
    di = np.sqrt(mass_ratio)                     # c/omega_pi in c/omega_pe
    omega_ci = v_alfven / np.sqrt(mass_ratio)    # in omega_pe
    B0 = v_alfven * np.sqrt(mass_ratio)          # upstream |B| in OSIRIS units

    dens_files = files(run_dir, "DENSITY/ions/charge")
    b_files = [files(run_dir, f"FLD/part_b{i}") for i in (1, 2, 3)]

    # ---- x1-t stack plots (average over the periodic x2 direction) ----
    dens_xt, bmag_xt, times = [], [], []
    for k, fn in enumerate(dens_files):
        n, t, ext = load(fn)
        b = np.sqrt(sum(load(bf[k])[0] ** 2 for bf in b_files))
        dens_xt.append(n.mean(axis=0))
        bmag_xt.append(b.mean(axis=0) / B0)
        times.append(t)
    times = np.array(times) * omega_ci
    x1_ext = np.array(ext[:2]) / di
    xt_extent = (*x1_ext, times[0], times[-1])

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    fig.suptitle(f"{run_dir.name}   (m_i/m_e = {mass_ratio:g}, v_A/c = {v_alfven:g})")

    ax = axes[0, 0]
    im = ax.imshow(np.array(dens_xt), origin="lower", aspect="auto", extent=xt_extent, cmap="viridis")
    fig.colorbar(im, ax=ax, label=r"$n_i / n_0$")
    ax.set(xlabel=r"$x_1\ [d_i]$", ylabel=r"$t\ [\omega_{ci}^{-1}]$", title="ion density (x2-averaged)")

    ax = axes[0, 1]
    im = ax.imshow(np.array(bmag_xt), origin="lower", aspect="auto", extent=xt_extent, cmap="magma")
    fig.colorbar(im, ax=ax, label=r"$|B| / B_0$")
    ax.set(xlabel=r"$x_1\ [d_i]$", ylabel=r"$t\ [\omega_{ci}^{-1}]$", title="|B| (x2-averaged)")

    ax = axes[0, 2]
    ax.plot(np.linspace(*x1_ext, len(dens_xt[-1])), dens_xt[-1], label=r"$n_i / n_0$")
    ax.plot(np.linspace(*x1_ext, len(bmag_xt[-1])), bmag_xt[-1], label=r"$|B| / B_0$")
    ax.set(xlabel=r"$x_1\ [d_i]$", title=f"profiles at t = {times[-1]:.2f} / $\\omega_{{ci}}$")
    ax.legend()

    # ---- last-dump snapshots ----
    n, t, ext = load(dens_files[-1])
    b = np.sqrt(sum(load(bf[-1])[0] ** 2 for bf in b_files)) / B0
    extent_di = np.array(ext) / di

    ax = axes[1, 0]
    im = ax.imshow(n, origin="lower", aspect="auto", extent=extent_di, cmap="viridis")
    fig.colorbar(im, ax=ax, label=r"$n_i / n_0$")
    ax.set(xlabel=r"$x_1\ [d_i]$", ylabel=r"$x_2\ [d_i]$", title="ion density")

    ax = axes[1, 1]
    im = ax.imshow(b, origin="lower", aspect="auto", extent=extent_di, cmap="magma")
    fig.colorbar(im, ax=ax, label=r"$|B| / B_0$")
    ax.set(xlabel=r"$x_1\ [d_i]$", ylabel=r"$x_2\ [d_i]$", title="|B|")

    ax = axes[1, 2]
    pha, _, pext = load(files(run_dir, "PHA/p1x1/ions")[-1])
    pext = (pext[0] / di, pext[1] / di, pext[2], pext[3])
    im = ax.imshow(np.log10(np.abs(pha) + 1e-12), origin="lower", aspect="auto", extent=pext,
                   cmap="inferno", vmin=np.log10(np.abs(pha).max()) - 4)
    fig.colorbar(im, ax=ax, label="log10 f")
    ax.set(xlabel=r"$x_1\ [d_i]$", ylabel=r"$p_1\ [m_i c]$", title="ion phase space")

    out = args.output or run_dir / "quicklook.png"
    fig.savefig(out, dpi=120)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
