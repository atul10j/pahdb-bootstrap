"""Fit a synthetic mixture with a small made-up template matrix (no PAHdb data needed)."""
import pickle
import shutil

import numpy as np

import pahdb_bootstrap as pb


def toy_database(species=90, seed=5):
    """A dictionary laid out like pyPAHdb's precomputed file, with invented spectra.

    Ions get stronger 6-9 micron bands and neutrals stronger 11-13 micron bands, as in real PAHs.
    """
    rng = np.random.default_rng(seed)
    nu = np.arange(600.0, 2100.0, 2.0)
    charge = np.repeat([0, 1, -1], species // 3)
    size = rng.integers(20, 130, species)
    centres, matrix = np.array([1610, 1300, 1160, 890, 790]), []
    for q in charge:
        strength = np.array([0.35, 0.5, 0.35, 1.0, 0.5]) if q == 0 else np.array([1.0, 1.3, 0.7, 0.35, 0.2])
        strength = strength * rng.uniform(0.6, 1.4, 5)
        shift = rng.normal(0, 12, 5)
        matrix.append(sum(s * np.exp(-0.5 * ((nu - c - d) / 14)**2) for s, c, d in zip(strength, centres, shift)))
    return dict(abscissa=nu, matrix=np.array(matrix).T, properties=dict(charge=charge, size=size))


def mixture(data, ionised=0.4, noise=0.01, seed=6):
    """Spectrum of ten species with the given ionised fraction on the grid of ``data``."""
    rng = np.random.default_rng(seed)
    weights = np.zeros(data["matrix"].shape[1])
    neutral, ions = np.where(data["charge"] == 0)[0], np.where(data["charge"] != 0)[0]
    for group, share in ((rng.choice(neutral, 5, replace=False), 1 - ionised), (rng.choice(ions, 5, replace=False), ionised)):
        weights[group] = share / 5
    y = data["matrix"] @ weights
    return y + rng.normal(0, noise * y.max(), len(y)), weights


if __name__ == "__main__":
    with open("example_precomputed.pkl", "wb") as fh:
        pickle.dump(toy_database(), fh)
    pb.main(["matrix", "example_precomputed.pkl", "--out", "example_matrix.npz"])
    with np.load("example_matrix.npz") as f:
        data = dict(f)
    np.savetxt("example_spectrum.dat", np.c_[data["grid"], mixture(data)[0]])
    print("input: ionised fraction 0.400")
    pb.main(["fit", "example_spectrum.dat", "--matrix", "example_matrix.npz", "--draws", "50", "--out", "example_results"])
    shutil.copy("example_results/example_spectrum_pahdb.png", "example.png")
