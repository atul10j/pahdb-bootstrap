import os
import pickle
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import example as ex
import pahdb_bootstrap as pb


@pytest.fixture(scope="module")
def pkl(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "precomputed.pkl"
    with open(path, "wb") as fh:
        pickle.dump(ex.toy_database(), fh)
    return path


@pytest.fixture(scope="module")
def data(pkl):
    return pb.build_matrix(pkl)


def test_matrix_is_interpolated_in_wavenumber(data):
    toy = ex.toy_database()
    assert data["matrix"].shape == (1001, 90)
    assert data["grid"][0] == 5.0 and data["grid"][-1] == 15.0
    k = 620                                                       # 11.2 micron
    expected = np.interp(1e4 / data["grid"][k], toy["abscissa"], toy["matrix"][:, 7])
    assert data["matrix"][k, 7] == pytest.approx(expected)


def test_noise_free_mixture_is_recovered(data):
    y, weights = ex.mixture(data, ionised=0.4, noise=0.0)
    r, model = pb.fit(y, data)
    assert r["ionised"] == pytest.approx(0.4, abs=1e-3)
    assert r["N_C"] == pytest.approx((weights * data["size"]).sum(), rel=1e-3)
    assert np.allclose(model, y, atol=1e-6 * y.max()) and r["error"] < 1e-5


def test_fractions_add_up_and_ignore_the_flux_scale(data):
    y, _ = ex.mixture(data)
    a, b = pb.fit(y, data)[0], pb.fit(1e-3 * y, data)[0]
    assert a["neutral"] + a["cation"] + a["anion"] == pytest.approx(1)
    assert a["small"] + a["medium"] + a["large"] == pytest.approx(1)
    assert all(a[q] == pytest.approx(b[q], rel=1e-6, abs=1e-9) for q in pb.QUANTITIES)


def test_rebin_and_gaps(data):
    wave = np.arange(5.0, 12.0, 0.002)
    y = pb.rebin(wave, 2 * wave, data["grid"])
    assert np.isnan(y[data["grid"] > 12.01]).all()
    inner = (data["grid"] > 5.01) & (data["grid"] < 11.98)
    assert np.allclose(y[inner], 2 * data["grid"][inner], atol=0.01)
    spectrum, _ = ex.mixture(data, noise=0.0)
    spectrum[300:340] = np.nan
    r, model = pb.fit(spectrum, data)
    assert np.isnan(model[300:340]).all() and r["ionised"] == pytest.approx(0.4, abs=0.01)


def test_bootstrap_is_reproducible_and_covers_the_input(data):
    y, _ = ex.mixture(data)
    best, _, one = pb.bootstrap(y, data, draws=20, seed=1)
    _, _, two = pb.bootstrap(y, data, draws=20, seed=1, jobs=2)
    assert one == two
    lo, median, hi = one["ionised"]
    assert lo <= median <= hi and abs(median - 0.4) < 0.05
    assert pb.bootstrap(y, data, draws=0)[2] == {}


def test_empty_input_is_refused(data):
    with pytest.raises(ValueError):
        pb.fit(np.full(1001, np.nan), data)
    with pytest.raises(ValueError):
        pb.fit(-np.ones(1001), data)


def test_command_line(tmp_path, pkl, capsys):
    pb.main(["matrix", str(pkl), "--out", str(tmp_path / "m.npz"), "--range", "6", "13", "--step", "0.02"])
    with np.load(tmp_path / "m.npz") as f:
        data = dict(f)
    np.savetxt(tmp_path / "s.dat", np.c_[data["grid"] * 1.01, ex.mixture(data)[0]])
    pb.main(["fit", str(tmp_path / "s.dat"), "--matrix", str(tmp_path / "m.npz"), "--z", "0.01", "--draws", "4",
             "--out", str(tmp_path / "out")])
    assert "ionised" in capsys.readouterr().out
    assert sorted(os.listdir(tmp_path / "out")) == ["s_pahdb.csv", "s_pahdb.png", "s_pahdb_fit.dat"]
