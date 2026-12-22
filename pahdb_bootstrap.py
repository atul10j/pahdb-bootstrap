"""Fit PAH emission spectra with the pyPAHdb template matrix and bootstrap the result.

A spectrum is fitted by non-negative least squares with precomputed emission spectra of the NASA
Ames PAH IR Spectroscopic Database, as pyPAHdb does. The bootstrap refits the best model plus its
residuals multiplied by random normal numbers, which gives ranges for the charge and size fractions.

Command line
  python pahdb_bootstrap.py matrix PRECOMPUTED.pkl --out matrix.npz [--range 5 15] [--step 0.01]
  python pahdb_bootstrap.py fit SPECTRUM --matrix matrix.npz [--z 0.005] [--draws 100] [--jobs 4]

SPECTRUM is a text file with observed wavelength (micron) and PAH flux density (any unit linear in
F_nu) after subtraction of the continuum and the emission lines.
"""
import argparse
import csv
import os
import pickle
from multiprocessing import Pool

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import nnls

SMALL, MEDIUM = 50, 70                               # carbon atoms; size classes used by pyPAHdb
QUANTITIES = ("ionised", "neutral", "cation", "anion", "small", "medium", "large", "N_C", "error")


def build_matrix(path, start=5.0, end=15.0, step=0.01):
    """Interpolate a pyPAHdb ``precomputed*.pkl`` onto an even wavelength grid (micron).

    Unpickling can run code: only open files that pyPAHdb itself downloaded.
    """
    with open(path, "rb") as fh:
        data = pickle.load(fh, encoding="latin1")
    grid = np.round(np.arange(start, end + step / 2, step), 6)
    x = np.asarray(data["abscissa"], float)                                   # wavenumber, cm^-1
    order = np.argsort(x)
    spectra = np.asarray(data["matrix"], float)[order]
    matrix = np.column_stack([np.interp(1e4 / grid, x[order], column) for column in spectra.T])
    return dict(grid=grid, matrix=matrix, charge=np.asarray(data["properties"]["charge"]).astype(int),
                size=np.asarray(data["properties"]["size"]).astype(int))


def rebin(wave, flux, grid):
    """Mean flux in the bins around the grid points; empty bins are NaN."""
    half = 0.5 * (grid[1] - grid[0])
    index = np.digitize(wave, np.r_[grid - half, grid[-1] + half]) - 1
    ok = (index >= 0) & (index < len(grid)) & np.isfinite(flux)
    count = np.bincount(index[ok], minlength=len(grid))
    total = np.bincount(index[ok], weights=flux[ok], minlength=len(grid))
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def fit(spectrum, data):
    """NNLS fit of a spectrum on the matrix grid. Returns the fractions and the fitted spectrum.

    "error" is the integral of |fit - data| over the integral of the data, both in wavenumber.
    """
    ok = np.isfinite(spectrum)
    if ok.sum() < 10:
        raise ValueError("fewer than 10 points of the spectrum fall on the matrix grid")
    m, y = data["matrix"][ok], spectrum[ok]
    if y.max() <= 0:
        raise ValueError("the spectrum has no positive flux; is the continuum over-subtracted?")
    weights, _ = nnls(m / m.max(), y / y.max(), maxiter=50 * m.shape[1])
    weights *= y.max() / m.max()
    if weights.sum() == 0:
        raise ValueError("no template contributes to the fit")
    model = np.full_like(spectrum, np.nan)
    model[ok] = m @ weights
    share = weights / weights.sum()
    charge, size = data["charge"], data["size"]
    nu = 1e4 / data["grid"][ok]
    result = dict(neutral=share[charge == 0].sum(), cation=share[charge > 0].sum(), anion=share[charge < 0].sum(),
                  small=share[size <= SMALL].sum(), medium=share[(size > SMALL) & (size <= MEDIUM)].sum(),
                  large=share[size > MEDIUM].sum(), N_C=(share * size).sum(),
                  error=abs(trapezoid(np.abs(model[ok] - y), nu) / trapezoid(y, nu)))
    result["ionised"] = result["cation"] + result["anion"]
    return result, model


_shared = {}


def _start_worker(data, model, residual):
    _shared.update(data=data, model=model, residual=residual)


def _draw(seed):
    noise = np.random.default_rng(seed).standard_normal(len(_shared["model"]))
    return fit(_shared["model"] + _shared["residual"] * noise, _shared["data"])[0]


def bootstrap(spectrum, data, draws=100, seed=0, jobs=1):
    """Best fit, fitted spectrum and {quantity: (16th, 50th, 84th percentile)} of the refits."""
    best, model = fit(spectrum, data)
    residual = np.where(np.isfinite(spectrum), spectrum - model, 0.0)
    seeds = np.random.SeedSequence(seed).spawn(draws)
    if jobs > 1:
        with Pool(jobs, _start_worker, (data, model, residual)) as pool:
            sample = pool.map(_draw, seeds)
    else:
        _start_worker(data, model, residual)
        sample = [_draw(s) for s in seeds]
    ranges = {q: tuple(np.percentile([s[q] for s in sample], [16, 50, 84])) for q in QUANTITIES} if draws else {}
    return best, model, ranges


# ---------------------------------------------------------------- command line

def run_matrix(args):
    data = build_matrix(args.pickle, *args.range, args.step)
    np.savez_compressed(args.out, **data)
    print(f"{data['matrix'].shape[1]} species on {len(data['grid'])} wavelengths -> {args.out}")


def run_fit(args):
    with np.load(args.matrix) as stored:
        data = {k: stored[k] for k in ("grid", "matrix", "charge", "size")}
    wave, flux = np.loadtxt(args.spectrum, usecols=(0, 1), unpack=True)
    y = rebin(wave / (1 + args.z), flux, data["grid"])
    best, model, ranges = bootstrap(y, data, args.draws, args.seed, args.jobs)
    print(f"{'':9s}{'best':>8s}" + (f"{'median':>9s}{'16 %':>8s}{'84 %':>8s}" if ranges else ""))
    for q in QUANTITIES:
        line = f"{q:9s}{best[q]:8.3f}"
        if ranges:
            line += f"{ranges[q][1]:9.3f}{ranges[q][0]:8.3f}{ranges[q][2]:8.3f}"
        print(line)
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        stem = os.path.join(args.out, os.path.splitext(os.path.basename(args.spectrum))[0])
        with open(stem + "_pahdb.csv", "w", newline="") as fh:
            out = csv.writer(fh)
            out.writerow(["quantity", "best", "p16", "median", "p84"])
            out.writerows([[q, f"{best[q]:.5g}"] + [f"{v:.5g}" for v in ranges.get(q, ())] for q in QUANTITIES])
        np.savetxt(stem + "_pahdb_fit.dat", np.c_[data["grid"], y, model], fmt="%.6e",
                   header="rest_wave_um data fit")
        plot(data["grid"], y, model, best, stem + "_pahdb.png")
        print("results in", args.out)


def plot(grid, y, model, best, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.4))
    top = np.nanmax(y)
    ax.plot(grid, y / top, color="0.55", lw=1.6, label="spectrum")
    ax.plot(grid, model / top, color="#0072B2", lw=1, label="PAHdb fit")
    ax.set(xlabel="Rest wavelength (µm)", ylabel="Normalised flux density",
           title=f"ionised {best['ionised']:.2f}, large {best['large']:.2f}, "
                 f"mean size {best['N_C']:.0f} C, error {best['error']:.2f}")
    ax.title.set_fontsize(10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("matrix", help="convert the matrix file that pyPAHdb downloads")
    m.add_argument("pickle")
    m.add_argument("--out", default="matrix.npz")
    m.add_argument("--range", nargs=2, type=float, default=(5.0, 15.0), metavar=("START", "END"))
    m.add_argument("--step", type=float, default=0.01)
    m.set_defaults(run=run_matrix)
    f = sub.add_parser("fit", help="fit one spectrum")
    f.add_argument("spectrum")
    f.add_argument("--matrix", default="matrix.npz")
    f.add_argument("--z", type=float, default=0.0, help="redshift (default 0)")
    f.add_argument("--draws", type=int, default=100, help="bootstrap refits (0: none)")
    f.add_argument("--jobs", type=int, default=1, help="parallel processes")
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--out", help="folder for the table, the fitted spectrum and a figure")
    f.set_defaults(run=run_fit)
    args = p.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
