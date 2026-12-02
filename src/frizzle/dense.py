"""Dense numpy re-implementation of frizzle (Hogg & Casey 2024): the SAME real Fourier model (same x scaling, same modes), with explicit design
matrices instead of NUFFTs and no jax. For modest mode counts (~100-300) this is several times faster than frizzle's JAX/NUFFT path, and it batches
many independent solves (chunks, stars) into single batched BLAS/LAPACK calls. Self-contained: drop into the frizzle package as frizzle/dense.py."""
import numpy as np


def _basis(x, h):
    """Design matrix (..., len(x), 2h+1), columns [1, cos kx, sin kx], k=1..h. Same span as frizzle's _pre_matvec + nufft2 basis (its sin columns are
    -sin; sign does not change y_star or C_star)."""
    z = np.exp(1j * x)[..., None]
    P = np.cumprod(np.broadcast_to(z, z.shape[:-1] + (h,)), axis=-1)  # z^k = cos kx + i sin kx
    return np.concatenate([np.ones(x.shape + (1,)), P.real, P.imag], axis=-1)


def frizzle_dense_batched(λ_out, λ, flux, ivar, n_modes, n_out=None, full_cov=False):
    """B independent frizzle solves with equal n_modes (odd).

    :param λ_out: (B, n_out_max) output grids (ascending); rows shorter than n_out_max are padded (values ignored past n_out[b]).
    :param λ, flux, ivar: (B, n_max) inputs; pad with ivar = 0 (a masked pixel is just ivar 0). Inputs must lie in [λ_out[b,0], λ_out[b,n_out[b]-1]].
    :param n_out: (B,) true output lengths (default: all n_out_max).
    :returns: y_star (B, n_out_max), C_star (B, n_out_max) variances, or (B, n_out_max, n_out_max) if full_cov, and the dict
        {theta (B, n_modes), model (B, n_max) = fitted model at the inputs, lam_min (B,), scale (B,)}.
    """
    λ_out, λ, flux, ivar = (np.asarray(v, float) for v in (λ_out, λ, flux, ivar))
    assert n_modes % 2 == 1 and n_modes >= 3
    B, no = λ_out.shape
    n_out = np.full(B, no) if n_out is None else np.asarray(n_out)
    lo = λ_out[:, 0]; hi = λ_out[np.arange(B), n_out - 1]
    small = (hi - lo) / (1 + n_out); scale = (1 - small) * 2 * np.pi / (hi - lo)  # exactly frizzle's
    h = n_modes // 2
    A = _basis((λ - lo[:, None]) * scale[:, None], h); AO = _basis((λ_out - lo[:, None]) * scale[:, None], h)
    AT = A.transpose(0, 2, 1); ATW = AT * ivar[:, None, :]
    # one solve for theta and for all output rows: (A^T W A) [theta | A_out^T] = [A^T W f | A_out^T]; LU, not Cholesky, as in frizzle (ill-conditioning)
    S = np.linalg.solve(ATW @ A, np.concatenate([ATW @ flux[..., None], AO.transpose(0, 2, 1)], axis=2))
    theta = S[..., 0]; y = np.einsum("bom,bm->bo", AO, theta)
    C = np.einsum("bom,bmp->bop", AO, S[..., 1:]) if full_cov else np.einsum("bom,bmo->bo", AO, S[..., 1:])
    return y, C, dict(theta=theta, model=np.einsum("bnm,bm->bn", A, theta), lam_min=lo, scale=scale)


_TAB = {}


def _table(c, n, h):
    """Shared phase table exp(i m c j), m=0..h, j=0..n-1 (same for every chunk, exposure and star with this angular step c)."""
    key = (c, n, h)
    if key not in _TAB:
        if len(_TAB) > 64: _TAB.clear()
        _TAB[key] = np.exp(1j * c * np.arange(h + 1)[:, None] * np.arange(n)[None])
    return _TAB[key]


def frizzle_dense_grid(Wg, Yg, phi, c, M, no):
    """Same solve as frizzle_dense_batched for inputs on a shifted integer grid: input (e, j) sits at angle c*j + phi[e] (j = 0..K-1) and the output
    pixels at c*j (j = 0..no-1). Weighted Gram of the Fourier basis is Toeplitz in the mode difference, so only the 2M-1 weight moments
    sum_p w_p exp(i k theta_p) are needed; they come from one GEMM against a phase table shared by all stars, times a per-exposure phase.
    :param Wg, Yg: (B, E, K) inverse variance (0 = absent) and flux on the grid; phi: (B, E); M odd.
    :returns: y (B, no), var (B, no) diagonal of C_star, model (B, E, K) at the grid points."""
    B, E, K = Wg.shape; h = M // 2
    T = _table(c, K, 2 * h); To = _table(c, no, h)
    Tt = np.ascontiguousarray(np.concatenate([T.real.T, T.imag.T], 1))  # (K, 2(2h+1))
    U = (np.concatenate([Wg, Wg * Yg]).reshape(2 * B * E, K) @ Tt).reshape(2, B, E, 2, 2 * h + 1)
    U = U[..., 0, :] + 1j * U[..., 1, :]
    Ph = np.exp(1j * np.arange(2 * h + 1) * phi[..., None])  # (B, E, 2h+1)
    s = (Ph * U[0]).sum(1)  # (B, 2h+1) moments, k >= 0
    r = (Ph[..., :h + 1] * U[1][..., :h + 1]).sum(1)
    cs, d = s.real, s.imag; dp = np.concatenate([-d[:, :0:-1], d], 1)  # d_k for k = -2h..2h
    m = np.arange(1, h + 1); dm = np.abs(m[:, None] - m[None]); sm = m[:, None] + m[None]
    cc = 0.5 * (cs[:, dm] + cs[:, sm]); ss = 0.5 * (cs[:, dm] - cs[:, sm]); sc = 0.5 * (dp[:, 2 * h + m[None] - m[:, None]] + dp[:, 2 * h + sm])
    G = np.empty((B, M, M)); G[:, 0, 0] = cs[:, 0]; G[:, 0, 1:h + 1] = G[:, 1:h + 1, 0] = cs[:, 1:h + 1]; G[:, 0, h + 1:] = G[:, h + 1:, 0] = d[:, 1:h + 1]
    G[:, 1:h + 1, 1:h + 1] = cc; G[:, 1:h + 1, h + 1:] = sc; G[:, h + 1:, 1:h + 1] = sc.transpose(0, 2, 1); G[:, h + 1:, h + 1:] = ss
    AOT = np.concatenate([np.ones((1, no)), To.real[1:], To.imag[1:]])  # (M, no)
    rhs = np.concatenate([r.real[:, :1], r.real[:, 1:], r.imag[:, 1:]], 1)[..., None]
    S = np.linalg.solve(G, np.concatenate([rhs, np.broadcast_to(AOT, (B, M, no))], 2))  # LU, as in frizzle (ill-conditioning)
    th = S[..., 0]; y = th @ AOT; v = np.einsum("mo,bmo->bo", AOT, S[..., 1:])
    q = np.concatenate([th[:, :1], th[:, 1:h + 1] - 1j * th[:, h + 1:]], 1)[:, None] * Ph[..., :h + 1]  # model = Re sum_m q_m exp(i m c j)
    Tm = To if K == no else _table(c, K, h)
    model = (q.real.reshape(B * E, h + 1) @ Tm.real - q.imag.reshape(B * E, h + 1) @ Tm.imag).reshape(B, E, K)
    return y, v, model


def _nearest(sorted_vals, q):
    """Distance from each q to the nearest of sorted_vals (inf if empty)."""
    if len(sorted_vals) == 0:
        return np.full(len(q), np.inf)
    j = np.clip(np.searchsorted(sorted_vals, q), 1, max(len(sorted_vals) - 1, 1))
    return np.minimum(np.abs(sorted_vals[np.minimum(j, len(sorted_vals) - 1)] - q), np.abs(sorted_vals[j - 1] - q))


def frizzle_dense(λ_out, λ, flux, ivar=None, mask=None, flags=None, censor_missing_regions=True, n_modes=None, diag_only=True):
    """Drop-in for frizzle.frizzle (same arguments and return convention) with numpy only.

    :param diag_only: return only diag(C_star) (default; cheaper) rather than the full covariance.
    :returns: (y_star, C_star, flags, meta); meta has 'model' (callable) and, if censoring, 'no_data_mask'.
    """
    λ_out = np.sort(np.asarray(λ_out, float)); λ = np.hstack(λ).astype(float) if isinstance(λ, (list, tuple)) else np.asarray(λ, float)
    flux = np.hstack(flux).astype(float) if isinstance(flux, (list, tuple)) else np.asarray(flux, float)
    mask = np.zeros(flux.size, bool) if mask is None else (np.hstack(mask) if isinstance(mask, (list, tuple)) else np.asarray(mask)).astype(bool)
    mask = mask | (λ < λ_out[0]) | (λ > λ_out[-1])
    ivar = np.ones_like(flux) if ivar is None else (np.hstack(ivar) if isinstance(ivar, (list, tuple)) else np.asarray(ivar, float))
    if n_modes is None:
        n_modes = min(len(λ_out), int((~mask).sum())); n_modes -= n_modes % 2 == 0
    k = ~mask
    y, C, aux = frizzle_dense_batched(λ_out[None], λ[k][None], flux[k][None], ivar[k][None], n_modes, full_cov=not diag_only)
    y, C = y[0], C[0]; lo, sc, th = aux["lam_min"][0], aux["scale"][0], aux["theta"][0]
    h = n_modes // 2
    meta = dict(model=lambda l: _basis((np.asarray(l, float) - lo) * sc, h) @ th)
    if censor_missing_regions:  # NaN where the nearest input is farther than one output pixel
        no_data = np.r_[_nearest(np.sort(λ), λ_out)[:-1] > np.diff(λ_out), False]
        meta["no_data_mask"] = no_data
        if no_data.any():
            y = np.where(no_data, np.nan, y)
            C = np.where(no_data, np.inf, C) if diag_only else np.where(no_data[:, None] | no_data[None], np.inf, C)
    fl = np.zeros(λ_out.size, np.uint64 if flags is None else np.asarray(flags).dtype)
    if flags is not None:
        flags = np.asarray(flags); within = np.diff(λ_out)
        for q in range(1 + int(np.log2(np.max(flags)))) if np.max(flags) > 0 else []:
            is_set = (flags & np.uint64(2 ** q)) > 0
            if is_set.any():
                fl[np.r_[_nearest(np.sort(λ[is_set]), λ_out)[:-1] <= within, False]] += 2 ** q
    return y, C, fl, meta
