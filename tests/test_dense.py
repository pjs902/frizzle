"""frizzle_dense vs frizzle (needs jax + frizzle). Run: pytest test_frizzle_dense.py"""
import os, sys
import numpy as np, pytest

from frizzle import dense as D


def _data(seed, n=900, m=60):
    rng = np.random.default_rng(seed); lo = np.linspace(0, 1, m)
    lam = np.sort(rng.uniform(0, 1, n)); ivar = rng.uniform(1, 5, n); flux = np.sin(8 * lam) + rng.standard_normal(n) / np.sqrt(ivar)
    return lo, lam, flux, ivar, rng.random(n) < 0.05


@pytest.mark.parametrize("n_modes", [None, 31, 45])
def test_matches_frizzle(n_modes):
    fz = pytest.importorskip("frizzle"); import jax; jax.config.update("jax_enable_x64", True)
    lo, lam, flux, ivar, mask = _data(0); flags = mask.astype(np.uint8)
    a = fz.frizzle(lo, lam, flux, ivar, mask, flags, True, n_modes); b = D.frizzle_dense(lo, lam, flux, ivar, mask, flags, True, n_modes, diag_only=False)
    np.testing.assert_allclose(b[0], np.asarray(a[0]), rtol=1e-5, atol=1e-6); np.testing.assert_allclose(b[1], np.asarray(a[1]), rtol=1e-5, atol=1e-8)  # frizzle's NUFFT is only ~1e-6 accurate; dense is exact
    np.testing.assert_array_equal(b[2], np.asarray(a[2])); np.testing.assert_allclose(b[3]["model"](lam), np.asarray(a[3]["model"](lam)), rtol=1e-5, atol=1e-6)
    c = D.frizzle_dense(lo, lam, flux, ivar, mask, flags, True, n_modes); np.testing.assert_allclose(c[1], np.diag(b[1]), rtol=1e-9)


def test_batched_matches_single():
    lo, lam, flux, ivar, _ = _data(1); lo2, lam2, flux2, ivar2, _ = _data(2, n=700)
    pad = lambda v, n: np.r_[v, np.zeros(n - len(v))]
    y, C, _ = D.frizzle_dense_batched(np.stack([lo, lo]), np.stack([lam, pad(lam2, 900)]), np.stack([flux, pad(flux2, 900)]), np.stack([ivar, pad(ivar2, 900)]), 31)
    for k, (l, f, v) in enumerate([(lam, flux, ivar), (lam2, flux2, ivar2)]):
        s = D.frizzle_dense(lo, l, f, v, n_modes=31, censor_missing_regions=False)
        np.testing.assert_allclose(y[k], s[0], rtol=1e-9, atol=1e-10); np.testing.assert_allclose(C[k], s[1], rtol=1e-8)
