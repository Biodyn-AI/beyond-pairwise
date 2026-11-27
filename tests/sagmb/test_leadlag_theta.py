"""Tests of ``sagmb.leadlag.theta`` (keys ``leadlag.grid_lags``, ``leadlag.theta_p``, ``leadlag.theta_s``,
``leadlag.secondary_estimands`` E3 and E4, ``shared.pair_orientation``, the zero-variance rule of ``leadlag.curves``
and the tie rule of ``sim.leadlag_truth``).

* the grid, the lag set and the lattice positions against the formulas of the key, computed here in floats;
* every statistic against a slow loop over lags written here with ``scipy.stats.pearsonr`` and ``spearmanr``;
* P1 (swap) and P2 (time reversal) exactly, bit for bit; P3 (affine image), P4 (shifted curve), P5 (increasing
  image);
* the tie tolerance against ranks grouped here; the two ways of ranking against each other; the peak-lag tie rule
  on constructed correlations; curves with zero variance and non-finite values;
* the batch forms against a loop over draws, and the block cuts against the uncut run.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_leadlag_theta.py``
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.stats import pearsonr, rankdata, spearmanr

from sagmb.common import rng
from sagmb.leadlag import theta as th

LAMS = (0.05, 0.10, 0.20)
U = np.arange(2001) / 2000.0


def smooth(label: str, shape: tuple, h: float = 0.05) -> np.ndarray:
    """Random smooth curves on the lattice, (2001, *shape): white noise on 400 bins under a Gaussian kernel."""
    centres = (np.arange(400) + 0.5) / 400
    k = np.exp(-0.5 * ((U[:, None] - centres[None, :]) / h) ** 2)
    k /= k.sum(axis=1, keepdims=True)
    return np.tensordot(k, rng(label).standard_normal((400,) + shape), axes=(1, 0))


def positions(lam: float) -> tuple[np.ndarray, np.ndarray]:
    """u_g and the lags of ``leadlag.grid_lags``, in floats."""
    g = np.arange(1, 102)
    n = int(round(lam * 100))
    return lam / 2 + (1 - lam) * (g - 1) / 100, np.arange(-n, n + 1) / 100


def lat(pos: np.ndarray) -> np.ndarray:
    k = np.rint(pos * 2000).astype(int)
    assert np.abs(pos * 2000 - k).max() < 1e-8
    return k


def chain_ranks(x: np.ndarray, tol_abs: float) -> np.ndarray:
    """Average ranks; sorted values are one tie group while each is equal to its predecessor or closer than tol."""
    order = np.argsort(x, kind="stable")
    xs = x[order]
    ranks = np.empty(x.size)
    i = 0
    while i < x.size:
        j = i + 1
        while j < x.size and (xs[j] == xs[j - 1] or xs[j] - xs[j - 1] < tol_abs):
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2
        i = j
    return ranks


def slow(mx: np.ndarray, my: np.ndarray, lam: float, s=None, tol: float | None = None) -> dict:
    """One pair at one window by a loop over lags; ``tol``: tie tolerance of the ranks (None: scipy's Spearman)."""
    u, taus = positions(lam)
    rp, rs = [], []
    for tau in taus:
        a, b = mx[lat(u - tau / 2)], my[lat(u + tau / 2)]
        rp.append(pearsonr(a, b)[0])
        if tol is None:
            rs.append(spearmanr(a, b)[0])
        else:
            rs.append(pearsonr(chain_ranks(a, tol * np.ptp(mx)), chain_ranks(b, tol * np.ptp(my)))[0])
    rp, rs = np.array(rp), np.array(rs)
    pos, neg, zero = taus > 1e-9, taus < -1e-9, int(np.argmin(np.abs(taus)))
    if s is None:
        s = -1.0 if rp[zero] < 0 else 1.0
    best = np.max(s * rp)
    ties = sorted((abs(t), -t) for t, r in zip(taus, s * rp) if r == best)      # smallest |tau|, then tau > 0
    a_p, a_s = rp[pos].mean() - rp[neg].mean(), rs[pos].mean() - rs[neg].mean()
    return dict(rp=rp, rs=rs, a_p=a_p, rho0=rp[zero], s=s, theta_p=s * a_p, a_s=a_s, theta_s=s * a_s,
                peak_lag=-ties[0][1], at_boundary=abs(ties[0][0] - lam) < 1e-9)


def fields(st: th.PairStats, i) -> dict:
    return {k: getattr(st, k)[i] for k in ("a_p", "rho0", "s", "theta_p", "a_s", "theta_s", "peak_lag",
                                           "at_boundary", "evaluable")}


def same_stats(a: th.PairStats, b: th.PairStats) -> None:
    for k in ("a_p", "rho0", "s", "theta_p", "a_s", "theta_s", "peak_lag", "at_boundary", "evaluable"):
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k), err_msg=k)


# ----------------------------------------------------------------------------
# Grid, lags, lattice positions
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("lam,n_lags,token", [(0.05, 11, "L005"), (0.10, 21, "L010"), (0.20, 41, "L020")])
def test_window_follows_grid_lags(lam, n_lags, token):
    w = th.window(lam)
    u, taus = positions(lam)
    assert w.n_lags == n_lags == w.lags.size and w.token == token and w.lam == lam
    np.testing.assert_allclose(w.lags, taus, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(w.lag_steps, np.arange(-(n_lags // 2), n_lags // 2 + 1))
    assert w.lags[0] == -lam and w.lags[-1] == lam and w.lags[w.n_half] == 0.0
    np.testing.assert_allclose(w.grid, u, rtol=0, atol=1e-15)
    assert w.grid.size == 101 and w.grid[0] == lam / 2 and abs(w.grid[-1] - (1 - lam / 2)) < 1e-15
    np.testing.assert_array_equal(w.grid_index, lat(u))
    for k, tau in enumerate(taus):                               # every position u_g -+ tau/2 is a lattice point
        np.testing.assert_array_equal(w.index_x[k], lat(u - tau / 2))
        np.testing.assert_array_equal(w.index_y[k], lat(u + tau / 2))
    assert w.index_x.min() == 0 and w.index_x.max() == 2000 and w.index_y.min() == 0 and w.index_y.max() == 2000
    np.testing.assert_allclose(th.lattice()[w.index_y], u[None, :] + taus[:, None] / 2, rtol=0, atol=1e-12)
    assert th.lattice().size == th.N_LATTICE == 2001 and th.lattice()[1] == 0.0005 and th.lattice()[-1] == 1.0
    assert th.window(lam) is w and not w.index_x.flags.writeable
    with pytest.raises(ValueError):
        w.grid[0] = 0.0


def test_window_refuses_positions_off_the_lattice():
    assert th.LAMBDAS == LAMS
    for bad in (0.12, 0.07, 0.015, 0.0, 1.0, -0.05):
        with pytest.raises(ValueError):
            th.window(bad)
    assert th.window(0.15).n_lags == 31                          # on the lattice, though not a candidate


# ----------------------------------------------------------------------------
# Against a slow loop with scipy
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("lam", LAMS)
def test_statistics_equal_a_slow_loop(lam):
    m = smooth("test.leadlag.theta.slow", (9,))
    m[:, 4] = np.round(m[:, 4], 1)                               # two curves with many equal values
    m[:, 7] = np.round(m[:, 7], 2)
    ix = np.array([0, 1, 2, 4, 4, 7, 8, 3])
    iy = np.array([1, 2, 3, 5, 7, 6, 0, 3])
    rp, rs = th.lag_correlations(m, ix, iy, lam)
    st = th.pair_statistics(m, ix, iy, lam)
    assert rp.shape == rs.shape == (th.window(lam).n_lags, ix.size) and st.theta_p.shape == (ix.size,)
    assert st.lam == lam
    for p in range(ix.size):
        ref = slow(m[:, ix[p]], m[:, iy[p]], lam)
        np.testing.assert_allclose(rp[:, p], ref["rp"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(rs[:, p], ref["rs"], rtol=0, atol=1e-12)
        got = fields(st, p)
        for k in ("a_p", "rho0", "theta_p", "a_s", "theta_s"):
            assert abs(got[k] - ref[k]) < 1e-12, (k, p)
        assert got["s"] == ref["s"] and got["evaluable"]
        assert abs(got["peak_lag"] - ref["peak_lag"]) < 1e-12 and got["at_boundary"] == ref["at_boundary"]
        assert got["theta_p"] == got["s"] * got["a_p"] and got["theta_s"] == got["s"] * got["a_s"]
    assert st.rho0[7] == 1.0 and st.theta_p[7] == 0.0 and st.theta_s[7] == 0.0      # a gene with itself
    assert (st.s == -1).any() and (st.s == 1).any()             # both orientations occur


def test_orientation_is_applied_once_and_can_be_passed_in():
    m = smooth("test.leadlag.theta.orient", (6,))
    ix, iy = np.array([0, 1, 2]), np.array([3, 4, 5])
    m[:, 3] = -m[:, 0] + 0.3 * m[:, 3]                           # a pair with rho_P(0) < 0
    st = th.pair_statistics(m, ix, iy, 0.10)
    assert st.s[0] == -1.0 and st.rho0[0] < 0 and st.theta_p[0] == -st.a_p[0] and st.theta_s[0] == -st.a_s[0]
    np.testing.assert_array_equal(st.s, th.orientation(st.rho0))
    flipped = th.pair_statistics(m, ix, iy, 0.10, s=-st.s)
    np.testing.assert_array_equal(flipped.a_p, st.a_p)           # the unoriented values do not move
    np.testing.assert_array_equal(flipped.rho0, st.rho0)
    np.testing.assert_array_equal(flipped.theta_p, -st.theta_p)
    np.testing.assert_array_equal(flipped.theta_s, -st.theta_s)
    np.testing.assert_array_equal(flipped.s, -st.s)
    ref = slow(m[:, 0], m[:, 3], 0.10, s=1.0)                    # the peak lag follows the orientation given
    assert abs(flipped.peak_lag[0] - ref["peak_lag"]) < 1e-12 and flipped.at_boundary[0] == ref["at_boundary"]
    with pytest.raises(ValueError):
        th.pair_statistics(m, ix, iy, 0.10, s=np.array([1.0, 0.5, 1.0]))
    with pytest.raises(ValueError):
        th.pair_statistics(m, ix, iy, 0.10, s=np.ones(2))
    with pytest.raises(ValueError):
        th.pair_statistics_windows(m, ix, iy, (0.05, 0.10), s={0.05: np.ones(3)})


def test_orientation_and_asymmetry_functions():
    np.testing.assert_array_equal(th.orientation([0.3, -0.2, 0.0, -0.0, np.nan]), [1.0, -1.0, 1.0, 1.0, np.nan])
    rho = rng("test.leadlag.theta.asym").uniform(-1, 1, (11, 4, 3))
    np.testing.assert_allclose(th.asymmetry(rho), rho[6:].mean(axis=0) - rho[:5].mean(axis=0), rtol=0, atol=1e-15)
    np.testing.assert_array_equal(th.asymmetry(rho[::-1]), -th.asymmetry(rho))
    assert th.asymmetry(np.array([0.1, 0.9, 0.4])) == pytest.approx(0.3)
    rho[2, 1, 1] = np.nan
    assert np.isnan(th.asymmetry(rho)[1, 1]) and np.isfinite(th.asymmetry(rho)).sum() == 11
    for bad in (np.zeros(4), np.zeros(1)):
        with pytest.raises(ValueError):
            th.asymmetry(bad)


# ----------------------------------------------------------------------------
# Properties P1 to P5
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("lam", LAMS)
def test_p1_swap_changes_the_sign_exactly(lam):
    m = smooth("test.leadlag.theta.p1", (10,))
    m[:, 9] = np.round(m[:, 9], 1)
    ix, iy = np.arange(0, 5), np.arange(5, 10)
    a, b = th.pair_statistics(m, ix, iy, lam), th.pair_statistics(m, iy, ix, lam)
    assert np.all(a.theta_p != 0) and np.all(a.theta_s != 0)
    for k in ("a_p", "theta_p", "a_s", "theta_s", "peak_lag"):
        np.testing.assert_array_equal(getattr(b, k), -getattr(a, k), err_msg=k)
    for k in ("rho0", "s", "at_boundary", "evaluable"):
        np.testing.assert_array_equal(getattr(b, k), getattr(a, k), err_msg=k)
    rp, rs = th.lag_correlations(m, ix, iy, lam)
    qp, qs = th.lag_correlations(m, iy, ix, lam)
    np.testing.assert_array_equal(qp, rp[::-1])                  # rho_YX(tau) = rho_XY(-tau)
    np.testing.assert_array_equal(qs, rs[::-1])


@pytest.mark.parametrize("lam", LAMS)
def test_p2_time_reversal_changes_the_sign_exactly(lam):
    """The code test of ``leadlag.direction_controls`` on lattice curves: theta(1 - u) = -theta(u), bit for bit."""
    m = smooth("test.leadlag.theta.p2", (10, 3))
    m[:, 8] = np.round(m[:, 8], 1)                               # ties do not break it
    ix, iy = np.array([0, 1, 2, 3, 8, 8]), np.array([4, 5, 6, 7, 9, 0])
    r = th.reverse_time(m)
    np.testing.assert_array_equal(r[0], m[-1])
    np.testing.assert_array_equal(r[700], m[1300])
    assert r.flags.c_contiguous and r is not m
    a, b = th.pair_statistics(m, ix, iy, lam), th.pair_statistics(r, ix, iy, lam)
    assert np.all(a.theta_p != 0) and np.all(a.theta_s != 0) and a.theta_p.shape == (6, 3)
    for k in ("a_p", "theta_p", "a_s", "theta_s", "peak_lag"):
        np.testing.assert_array_equal(getattr(b, k), -getattr(a, k), err_msg=k)
    for k in ("rho0", "s", "at_boundary", "evaluable"):          # rho_P(0) is invariant under time reversal
        np.testing.assert_array_equal(getattr(b, k), getattr(a, k), err_msg=k)
    ml = np.ascontiguousarray(np.moveaxis(m, 0, -1))
    rl = th.reverse_time(ml, lattice_last=True)
    np.testing.assert_array_equal(rl, np.moveaxis(r, 0, -1))
    same_stats(th.pair_statistics(rl, ix, iy, lam, lattice_last=True), b)
    with pytest.raises(ValueError):
        th.reverse_time(m[:-1])


@pytest.mark.parametrize("lam", LAMS)
def test_p3_affine_image_has_theta_p_zero(lam):
    x = smooth("test.leadlag.theta.p3", (40,))
    m = np.concatenate([x, 2.0 + 3.0 * x, 1.0 - 0.7 * x], axis=1)
    ix = np.tile(np.arange(40), 2)
    iy = np.arange(40, 120)
    sign = np.repeat([1.0, -1.0], 40)
    st = th.pair_statistics(m, ix, iy, lam)
    np.testing.assert_allclose(st.theta_p, 0.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(st.rho0, sign, rtol=0, atol=1e-12)
    assert np.abs(st.rho0).max() <= 1.0 and (np.abs(st.rho0) == 1.0).any()      # never beyond 1 by rounding
    np.testing.assert_array_equal(st.s, sign)
    np.testing.assert_array_equal(st.theta_s, 0.0)               # an affine image is a monotone one: exact
    np.testing.assert_array_equal(st.peak_lag, 0.0)              # |rho| <= 1 = s rho(0): the tie goes to lag 0
    assert not st.at_boundary.any()


def shifted_pair(lam: float, lag_steps: int, a: float, b: float, link=None) -> np.ndarray:
    """X and Y = a + b link(X(u - delta)) on the lattice, delta = ``lag_steps`` / 100.

    X is a broad bump with a slope: it has a landmark, and its autocorrelation over the grid is positive and falls
    with |lag| up to 0.2, the case in which P4 gives the sign of theta_P.
    """
    ext = (np.arange(-400, 2401)) / 2000.0                       # X on a longer stretch, so that Y is exact
    xe = np.exp(-0.5 * ((ext - 0.45) / 0.3) ** 2) + 0.15 * ext
    x = xe[400:2401]
    shifted = xe[400 - 20 * lag_steps:2401 - 20 * lag_steps]     # X(u - delta): delta is 20 lattice steps per 0.01
    y = a + b * (shifted if link is None else link(shifted))
    return np.stack([x, y], axis=1)


@pytest.mark.parametrize("lam", LAMS)
@pytest.mark.parametrize("b", [1.5, -0.8])
def test_p4_shifted_curve(lam, b):
    w = th.window(lam)
    for j in (w.n_half, 3, 1, -2, -w.n_half):                    # delta = j / 100, a lag of the window
        m = shifted_pair(lam, j, 0.4, b)
        rp, _ = th.lag_correlations(m, [0], [1], lam)
        st = th.pair_statistics(m, [0], [1], lam)
        assert abs(abs(rp[w.n_half + j, 0]) - 1.0) < 1e-12       # |rho_P(delta)| = 1
        assert st.s[0] == np.sign(b)                             # s b > 0
        assert np.sign(st.theta_p[0]) == np.sign(j)              # X's change precedes Y's for delta > 0
        assert st.peak_lag[0] == j / 100 and st.at_boundary[0] == (abs(j) == w.n_half)
        ref = slow(m[:, 0], m[:, 1], lam)
        assert abs(st.theta_p[0] - ref["theta_p"]) < 1e-12


@pytest.mark.parametrize("lam", LAMS)
def test_p5_increasing_image_has_theta_s_zero(lam):
    x = smooth("test.leadlag.theta.p5", (4,))
    m = np.concatenate([x, np.exp(x), x ** 3 + x, -np.exp(x)], axis=1)
    ix = np.tile(np.arange(4), 3)
    iy = np.arange(4, 16)
    st = th.pair_statistics(m, ix, iy, lam)
    np.testing.assert_array_equal(st.theta_s, 0.0)               # exactly, for increasing and for decreasing images
    np.testing.assert_array_equal(st.a_s, 0.0)
    assert np.all(np.abs(st.theta_p[:4]) > 1e-6)                 # the Pearson version is not zero under exp
    _, rs = th.lag_correlations(m, ix, iy, lam)
    np.testing.assert_array_equal(rs[th.window(lam).n_half], np.repeat([1.0, 1.0, -1.0], 4))
    # P6: a delay under a strictly increasing link gives rho_S(delta) = 1
    w = th.window(lam)
    for j in (2, -w.n_half):
        d = shifted_pair(lam, j, 0.0, 1.0, link=np.exp)
        assert th.lag_correlations(d, [0], [1], lam)[1][w.n_half + j, 0] == 1.0


# ----------------------------------------------------------------------------
# Peak lag
# ----------------------------------------------------------------------------


def test_peak_lag_tie_rule():
    n = 11                                                       # Lambda = 0.05: lags -0.05 .. 0.05, lag 0 at index 5

    def peak(values: dict, s=1.0, fill=0.0):
        rho = np.full(n, fill)
        for j, v in values.items():
            rho[5 + j] = v
        tau, edge = th.peak_lag(rho, s, 0.05)
        return float(tau), bool(edge)

    assert peak({3: 0.9}) == (0.03, False)
    assert peak({-3: 0.9, 3: 0.9}) == (0.03, False)              # the same |tau|: tau > 0
    assert peak({-2: 0.9, 3: 0.9}) == (-0.02, False)             # the smallest |tau| first
    assert peak({-1: 0.9, 1: 0.9, 0: 0.9, 4: 0.9}) == (0.0, False)
    assert peak({}) == (0.0, False)                              # all equal: lag 0
    assert peak({5: 0.9}) == (0.05, True) and peak({-5: 0.9}) == (-0.05, True)
    assert peak({-5: 0.9, 5: 0.9}) == (0.05, True)
    assert peak({-4: -0.9, 2: 0.5}, s=-1.0) == (-0.04, False)    # the argmax is of s rho
    assert peak({-4: -0.9, 4: -0.9, 2: 0.5}, s=-1.0) == (0.04, False)
    tau, edge = th.peak_lag(np.where(np.arange(n) == 2, np.nan, 0.5), 1.0, 0.05)
    assert np.isnan(tau) and not edge
    tau, edge = th.peak_lag(np.zeros(n), np.nan, 0.05)
    assert np.isnan(tau) and not edge
    rho = rng("test.leadlag.theta.peak").uniform(-1, 1, (21, 7, 2))
    s = np.where(rho[10] < 0, -1.0, 1.0)
    tau, edge = th.peak_lag(rho, s, 0.10)
    np.testing.assert_allclose(tau, (np.argmax(rho * s, axis=0) - 10) / 100, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(edge, np.abs(np.argmax(rho * s, axis=0) - 10) == 10)
    with pytest.raises(ValueError):
        th.peak_lag(np.zeros(11), 1.0, 0.10)


def test_peak_lag_refuses_an_orientation_with_fewer_axes_than_the_correlations():
    # 3 pairs x 3 draws: an orientation of shape (pairs,) would be paired with the draws by plain broadcasting
    rho = rng("test.leadlag.theta.peak_axes").uniform(-1, 1, (11, 3, 3))
    s = np.array([1.0, -1.0, -1.0])
    with pytest.raises(ValueError, match="orientation"):
        th.peak_lag(rho, s, 0.05)
    with pytest.raises(ValueError, match="orientation"):
        th.peak_lag(rho[:, :, :2], s, 0.05)                      # also where the numbers differ
    with pytest.raises(ValueError, match="orientation"):
        th.peak_lag(rho, np.ones((3, 2)), 0.05)                  # an axis of another length
    with pytest.raises(ValueError, match="orientation"):
        th.peak_lag(rho, np.ones((1, 3, 3)), 0.05)               # more axes than the correlations have
    tau, edge = th.peak_lag(rho, s[:, None], 0.05)               # (pairs, 1): one orientation per pair
    per_draw = th.peak_lag(rho, s[None, :], 0.05)[0]             # (1, draws): one per draw, what broadcasting took
    for p in range(3):
        for d in range(3):
            one, flag = th.peak_lag(rho[:, p, d], s[p], 0.05)    # one value for a series of correlations
            assert tau[p, d] == one and edge[p, d] == flag
            assert per_draw[p, d] == th.peak_lag(rho[:, p, d], s[d], 0.05)[0]
    assert not np.array_equal(per_draw, tau)                     # the two readings differ on these correlations
    full = np.broadcast_to(s[:, None], (3, 3))
    np.testing.assert_array_equal(th.peak_lag(rho, full, 0.05)[0], tau)
    np.testing.assert_array_equal(th.peak_lag(rho, -1.0, 0.05)[0], th.peak_lag(-rho, 1.0, 0.05)[0])
    # the caller of the module passes (pairs, draws): a batch of curves with one orientation per pair
    m = smooth("test.leadlag.theta.peak_axes.curves", (4, 3))
    ix, iy = np.array([0, 1, 2]), np.array([1, 2, 3])
    given = {0.05: np.array([1.0, -1.0, -1.0])}
    st = th.pair_statistics_windows(m, ix, iy, [0.05], s=given)[0.05]
    for d in range(3):
        one = th.pair_statistics_windows(m[:, :, d], ix, iy, [0.05], s=given)[0.05]
        np.testing.assert_array_equal(st.peak_lag[:, d], one.peak_lag)


# ----------------------------------------------------------------------------
# Ties and the tie tolerance
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("lam", LAMS)
def test_tie_tolerance_of_truth_curves(lam):
    """Values closer than 1e-9 times the range of the lattice curve are ties; the range is that of the whole curve."""
    assert th.TRUTH_TIE_TOL == 1e-9
    noise = rng("test.leadlag.theta.tol").standard_normal((2001, 2))
    x = 1.0 / (1.0 + np.exp(-(U - 0.3) / 0.02)) + 1e-12 * noise[:, 0]        # a flat tail with rounding-size noise
    y = np.exp(-0.5 * ((U - 0.6) / 0.1) ** 2) + 3e-10 * np.cumsum(np.abs(noise[:, 1]))   # steps near the tolerance
    z = smooth("test.leadlag.theta.tol.z", (1,))[:, 0]
    m = np.stack([x, y, z, 5.0 * x], axis=1)
    ix, iy = np.array([0, 1, 2, 3]), np.array([2, 2, 0, 1])
    rp, rs = th.lag_correlations(m, ix, iy, lam, tie_tol=th.TRUTH_TIE_TOL)
    rp0, rs0 = th.lag_correlations(m, ix, iy, lam)
    np.testing.assert_array_equal(rp, rp0)                       # the tolerance is for ranks only
    assert np.abs(rs - rs0).max() > 1e-4                         # and it changes them here
    for p in range(ix.size):
        ref = slow(m[:, ix[p]], m[:, iy[p]], lam, tol=1e-9)
        np.testing.assert_allclose(rs[:, p], ref["rs"], rtol=0, atol=1e-12)
        ref0 = slow(m[:, ix[p]], m[:, iy[p]], lam)
        np.testing.assert_allclose(rs0[:, p], ref0["rs"], rtol=0, atol=1e-12)
    st = th.pair_statistics(m, ix, iy, lam, tie_tol=1e-9)
    assert abs(st.a_s[0] - slow(x, z, lam, tol=1e-9)["a_s"]) < 1e-12
    # one pair of values inside the tolerance on a rising curve; at lag 0 the tie comes in with a new grid point
    r = np.stack([U ** 2 + U, z], axis=1)
    lone = {0.05: 1855, 0.10: 1828, 0.20: 1736}[lam]
    r[lone, 0] = r[1000, 0] + 1e-12
    assert np.isin([lone, 1000], th.window(lam).grid_index).all() and np.unique(r[:, 0]).size == 2001
    tied = th.lag_correlations(r, [0, 1], [1, 0], lam, tie_tol=1e-9)[1]
    for p, (a, b) in enumerate(((0, 1), (1, 0))):
        np.testing.assert_allclose(tied[:, p], slow(r[:, a], r[:, b], lam, tol=1e-9)["rs"], rtol=0, atol=1e-12)
    assert np.abs(tied - th.lag_correlations(r, [0, 1], [1, 0], lam)[1]).max() > 1e-6
    np.testing.assert_array_equal(rs[:, 3], th.lag_correlations(m, [0], [1], lam, tie_tol=1e-9)[1][:, 0])  # scale-free
    with pytest.raises(ValueError):
        th.lag_correlations(m, ix, iy, lam, tie_tol=-1.0)


def test_the_two_ways_of_ranking_agree():
    """Equal-value ties: ranks from the neighbouring window (no tolerance) and ranks by sorting give the same."""
    m = smooth("test.leadlag.theta.ranks", (12,))
    m[:, 3] = np.round(m[:, 3], 1)                               # long runs of equal values
    m[:, 4] = np.round(m[:, 4], 2)
    m[:, 5] = np.round(m[:, 5], 3)                               # a few equal values
    m[1000:, 6] = m[1000, 6]                                     # constant on half of the lattice
    m[:, 7] = np.where(U < 0.5, 0.0, U - 0.5)                    # constant, then rising
    m[:, 8] = np.sin(40 * U)                                     # many turns: far from sorted between lags
    # rising curves with one pair of equal values: the lag-0 window of 0.20 (0.10) holds both, the window that its
    # ranks start from holds one of them or none, so the tie comes in with the new values
    m[:, 9:] = (U ** 2 + U)[:, None]
    m[1736, 9] = m[1000, 9]                                      # 0.20: a new value equals a shared one
    m[1768, 10] = m[1752, 10]                                    # 0.20: two new values are equal
    m[1828, 11] = m[1000, 11]                                    # 0.10: a new value equals a shared one
    for lam, lone, both in ((0.20, 1736, 1000), (0.20, 1768, 1752), (0.10, 1828, 1000)):
        w, sl = th.window(lam), th._slots((th.window(lam),))
        assert sl.exact[w.n_half] and np.isin([lone, both], w.grid_index).all()
        assert not np.isin(lone, w.index_y[sl.prev[w.n_half]])
    ix, iy = np.repeat(np.arange(12), 12), np.tile(np.arange(12), 12)
    for lam in LAMS:
        a = th.lag_correlations(m, ix, iy, lam)[1]
        b = th.lag_correlations(m, ix, iy, lam, tie_tol=1e-300)[1]          # a tolerance: every window is sorted
        np.testing.assert_array_equal(a, b)
        assert np.isfinite(a).mean() > 0.8
    three = th.pair_statistics_windows(m, ix, iy)
    sorted_ = th.pair_statistics_windows(m, ix, iy, tie_tol=1e-300)
    for lam in LAMS:
        same_stats(three[lam], sorted_[lam])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                          # scipy warns on the constant windows
        for lam, pairs in ((0.20, (3 * 12 + 4, 6 * 12 + 7, 7 * 12 + 8, 5 * 12 + 3, 9 * 12 + 0, 0 * 12 + 10)),
                           (0.10, (11 * 12 + 1, 2 * 12 + 11, 5 * 12 + 9))):
            for p in pairs:                                      # and scipy on pairs with ties
                ref = slow(m[:, ix[p]], m[:, iy[p]], lam)
                got = th.lag_correlations(m, ix[p:p + 1], iy[p:p + 1], lam)[1][:, 0]
                ok = np.isfinite(ref["rs"])
                np.testing.assert_allclose(got[ok], ref["rs"][ok], rtol=0, atol=1e-12)
                assert np.isnan(got[~ok]).all()


def test_which_windows_are_sorted():
    """Without ties, only the windows without an exact predecessor are sorted; the ranks are those of scipy."""
    curve = np.ascontiguousarray(smooth("test.leadlag.theta.paths", (1,))[:, 0])
    tied = np.round(curve, 1)
    for lam, n_sorted in ((0.05, 11), (0.10, 9), (0.20, 8)):
        w = th.window(lam)
        sl = th._slots((w,))
        scratch = (np.empty(101), np.empty(101), np.empty(101, dtype=np.int64),
                   np.empty((w.n_lags, 101), dtype=np.int64))
        for values, tol, expect in ((curve, 0.0, n_sorted), (curve, 1e-300, w.n_lags), (tied, 0.0, w.n_lags)):
            has = np.zeros(w.n_lags, dtype=bool)
            cp, ssp = np.empty((w.n_lags, 101)), np.empty(w.n_lags)
            cr, ssr = np.empty((w.n_lags, 101)), np.empty(w.n_lags)
            th._fill_windows(values, sl.start, sl.stride, sl.prev, sl.qshift, sl.exact, True, tol, *scratch, has,
                             cp, ssp, cr, ssr)
            assert int(has.sum()) == expect and (expect == w.n_lags or not has[sl.exact].any())
            assert np.all(sl.prev < np.arange(w.n_lags)) and int(sl.exact.sum()) == w.n_lags - n_sorted
            win = values[w.index_y]
            np.testing.assert_array_equal(cr, rankdata(win, axis=1) - 51.0)
            np.testing.assert_array_equal(ssr, ((rankdata(win, axis=1) - 51.0) ** 2).sum(axis=1))
            np.testing.assert_allclose(cp, win - win.mean(axis=1, keepdims=True), rtol=0, atol=1e-14)
            np.testing.assert_allclose(ssp, win.var(axis=1) * 101, rtol=1e-12)


# ----------------------------------------------------------------------------
# Zero variance and non-finite curves
# ----------------------------------------------------------------------------


def test_zero_variance_and_non_finite_curves():
    m = smooth("test.leadlag.theta.flat", (8,))
    w05, w20 = th.window(0.05), th.window(0.20)
    m[:, 1] = 2.5                                                # constant everywhere
    m[w05.grid_index, 2] = 0.1                                   # constant on the u_g of 0.05 only
    m[w20.index_y[w20.n_half + 3], 3] = -1.0                     # constant on a shifted copy of the grid of 0.20
    m[:, 4] = np.nan
    m[1000, 5] = np.inf
    m[:, 6] = 0.1 * np.round(10 * m[:, 6])                       # ties, but not constant
    ix = np.array([0, 0, 0, 0, 0, 0, 1, 2, 3])
    iy = np.array([1, 2, 3, 4, 5, 6, 0, 0, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")                           # NaN results come without numpy warnings
        res = th.pair_statistics_windows(m, ix, iy)
    values = ("a_p", "rho0", "s", "theta_p", "a_s", "theta_s", "peak_lag")
    for lam in LAMS:
        st = res[lam]
        for p in (0, 3, 6):                                      # constant or NaN: not evaluable, all NaN
            assert not st.evaluable[p] and not st.at_boundary[p]
            assert all(np.isnan(getattr(st, k)[p]) for k in values)
        assert st.evaluable[5] and np.isfinite(st.theta_p[5]) and np.isfinite(st.theta_s[5])
    for p in (1, 7):                                             # constant over the u_g of 0.05 only
        assert not res[0.05].evaluable[p] and np.isnan(res[0.05].theta_p[p]) and np.isnan(res[0.05].rho0[p])
        assert res[0.10].evaluable[p] and np.isfinite(res[0.10].theta_p[p])
        assert res[0.20].evaluable[p] and np.isfinite(res[0.20].theta_s[p])
    # a curve constant on a shifted copy of the grid: evaluable, rho_P(0) and s defined, theta undefined
    for p, lag in ((2, 3), (8, -3)):                             # as Y the window is that of lag +3, as X of lag -3
        st = res[0.20]
        assert st.evaluable[p] and np.isfinite(st.rho0[p]) and abs(st.s[p]) == 1.0
        assert all(np.isnan(getattr(st, k)[p]) for k in ("a_p", "theta_p", "a_s", "theta_s", "peak_lag"))
        rp, rs = th.lag_correlations(m, ix[p:p + 1], iy[p:p + 1], 0.20)
        np.testing.assert_array_equal(np.flatnonzero(np.isnan(rp[:, 0])), [w20.n_half + lag])
        np.testing.assert_array_equal(np.flatnonzero(np.isnan(rs[:, 0])), [w20.n_half + lag])
        assert res[0.05].evaluable[p] and np.isfinite(res[0.05].theta_p[p])
    # the infinite value sits on u = 0.5, a grid point of every window: only the windows that hold it are lost
    for lam in LAMS:
        assert not res[lam].evaluable[4] and np.isnan(res[lam].theta_p[4]) and np.isnan(res[lam].rho0[4])
        w = th.window(lam)
        rp, rs = th.lag_correlations(m, [0], [5], lam)
        holds = (w.index_y == 1000).any(axis=1)
        assert holds[w.n_half] and 0 < holds.sum() < w.n_lags
        np.testing.assert_array_equal(np.isnan(rp[:, 0]), holds)
        np.testing.assert_array_equal(np.isnan(rs[:, 0]), holds)
    # the same with the tolerance (every window sorted)
    tol = th.pair_statistics_windows(m, ix, iy, tie_tol=1e-300)
    for lam in LAMS:
        same_stats(tol[lam], res[lam])


# ----------------------------------------------------------------------------
# Batch forms and blocks
# ----------------------------------------------------------------------------


def test_batch_forms_equal_a_loop_over_draws():
    m = smooth("test.leadlag.theta.batch", (7, 5))
    m[:, 6, 2] = 1.0                                             # one constant curve in one draw
    ix, iy = np.array([0, 1, 2, 6, 3]), np.array([3, 4, 5, 0, 6])
    full = th.pair_statistics_windows(m, ix, iy)
    assert list(full) == [0.05, 0.1, 0.2] and full[0.2].theta_p.shape == (5, 5)
    for lam in LAMS:
        one = th.pair_statistics(m, ix, iy, lam)
        same_stats(one, full[lam])                               # three windows in one pass = one window at a time
        for d in range(5):
            st = th.pair_statistics(m[:, :, d], ix, iy, lam)
            for k in ("a_p", "rho0", "s", "theta_p", "a_s", "theta_s", "peak_lag", "at_boundary", "evaluable"):
                np.testing.assert_array_equal(getattr(one, k)[:, d], getattr(st, k), err_msg=k)
        assert not one.evaluable[3, 2] and not one.evaluable[4, 2] and one.evaluable.sum() == 23
        rp, rs = th.lag_correlations(m, ix, iy, lam)
        assert rp.shape == (th.window(lam).n_lags, 5, 5)
        np.testing.assert_array_equal(rp[:, :, 3], th.lag_correlations(m[:, :, 3], ix, iy, lam)[0])
        np.testing.assert_array_equal(rs[:, :, 3], th.lag_correlations(m[:, :, 3], ix, iy, lam)[1])
    # lattice-last storage, two batch axes, float32 and a view that is not contiguous
    ml = np.ascontiguousarray(np.moveaxis(m, 0, -1))
    same_stats(th.pair_statistics(ml, ix, iy, 0.10, lattice_last=True), full[0.10])
    same_stats(th.pair_statistics(ml[:, 2], ix, iy, 0.10, lattice_last=True),
               th.pair_statistics(m[:, :, 2], ix, iy, 0.10))
    two = th.pair_statistics(m[:, :, :4].reshape(2001, 7, 2, 2), ix, iy, 0.05)
    assert two.theta_p.shape == (5, 2, 2)
    np.testing.assert_array_equal(two.theta_p.reshape(5, 4), full[0.05].theta_p[:, :4])
    view = np.asfortranarray(m)[:, ::-1][:, ::-1]
    same_stats(th.pair_statistics(view, ix, iy, 0.20), full[0.20])
    m32 = m.astype(np.float32)
    same_stats(th.pair_statistics(m32, ix, iy, 0.05), th.pair_statistics(m32.astype(np.float64), ix, iy, 0.05))
    # the full-data orientation on every draw; one orientation per pair and draw
    s_full = th.pair_statistics(m[:, :, 0], ix, iy, 0.10).s
    kept = th.pair_statistics(m, ix, iy, 0.10, s=s_full)
    np.testing.assert_array_equal(kept.s[:, 1:], np.repeat(s_full[:, None], 4, axis=1))
    np.testing.assert_array_equal(kept.theta_p, s_full[:, None] * full[0.10].a_p)
    np.testing.assert_array_equal(kept.theta_s, s_full[:, None] * full[0.10].a_s)
    both = th.pair_statistics_windows(m, ix, iy, (0.10, 0.20), s={0.10: s_full, 0.20: -full[0.20].s})
    same_stats(both[0.10], kept)
    np.testing.assert_array_equal(both[0.20].theta_p, -full[0.20].theta_p)


def test_separate_y_curves_and_spearman_subset():
    m = smooth("test.leadlag.theta.my", (4, 6))
    x_fixed, y_draws = m[:, :2, 0], m[:, 2:, :]
    ix, iy = np.array([0, 1, 1]), np.array([0, 1, 0])
    joint = np.concatenate([np.repeat(x_fixed[:, :, None], 6, axis=2), y_draws], axis=1)
    ref = th.pair_statistics(joint, ix, iy + 2, 0.10)
    same_stats(th.pair_statistics(x_fixed, ix, iy, 0.10, m_y=y_draws), ref)          # X fixed, Y per draw
    same_stats(th.pair_statistics(joint[:, :2], ix, iy, 0.10, m_y=y_draws), ref)     # both per draw
    back = th.pair_statistics(y_draws, iy, ix, 0.10, m_y=x_fixed)                    # X per draw, Y fixed
    np.testing.assert_array_equal(back.theta_p, -ref.theta_p)
    assert th.pair_statistics(x_fixed, ix, iy, 0.10, m_y=y_draws[:, :, 0]).theta_p.shape == (3,)
    with pytest.raises(ValueError):
        th.pair_statistics(joint[:, :2, :4], ix, iy, 0.10, m_y=y_draws)
    # rho_S for a subset of the pairs only
    mask = np.array([True, False, True])
    part = th.pair_statistics(joint, ix, iy + 2, 0.10, spearman=mask)
    for k in ("a_p", "rho0", "s", "theta_p", "peak_lag", "at_boundary", "evaluable"):
        np.testing.assert_array_equal(getattr(part, k), getattr(ref, k), err_msg=k)
    np.testing.assert_array_equal(part.theta_s[mask], ref.theta_s[mask])
    assert np.isnan(part.theta_s[1]).all() and np.isnan(part.a_s[1]).all()
    none = th.pair_statistics(joint, ix, iy + 2, 0.10, spearman=False)
    assert np.isnan(none.theta_s).all() and th.lag_correlations(joint, ix, iy + 2, 0.10, spearman=False)[1] is None
    np.testing.assert_array_equal(none.theta_p, ref.theta_p)
    rs = th.lag_correlations(joint, ix, iy + 2, 0.10, spearman=mask)[1]
    assert np.isnan(rs[:, 1]).all() and np.isfinite(rs[:, mask]).all()
    with pytest.raises(ValueError):
        th.pair_statistics(joint, ix, iy + 2, 0.10, spearman=np.array([True, False]))


def test_block_cuts_do_not_change_the_result(monkeypatch):
    m = smooth("test.leadlag.theta.blocks", (30, 7))
    m[:, 11] = np.round(m[:, 11], 1)
    g = rng("test.leadlag.theta.blocks.pairs")
    ix, iy = g.integers(0, 30, 80), g.integers(0, 30, 80)
    mask = g.random(80) < 0.6
    ref = th.pair_statistics_windows(m, ix, iy, spearman=mask)
    ref_y = th.pair_statistics(m[:, :10, 0], ix % 10, iy, 0.10, m_y=m)
    ref_rho = th.lag_correlations(m, ix, iy, 0.20, spearman=mask)
    for name, size in (("_WINDOW_BYTES", 73 * 101 * 8 * 9), ("_RHO_BYTES", 73 * 8 * 50),
                       ("_GATHER_BYTES", 2001 * 8 * 45), ("_KEEP_BYTES", 0)):
        with monkeypatch.context() as mp:
            mp.setattr(th, name, size)                           # a few genes, pairs or draws per block
            got = th.pair_statistics_windows(m, ix, iy, spearman=mask)
            for lam in LAMS:
                same_stats(got[lam], ref[lam])
            same_stats(th.pair_statistics(m[:, :10, 0], ix % 10, iy, 0.10, m_y=m), ref_y)
            rho = th.lag_correlations(m, ix, iy, 0.20, spearman=mask)
            np.testing.assert_array_equal(rho[0], ref_rho[0])
            np.testing.assert_array_equal(rho[1], ref_rho[1])
    with monkeypatch.context() as mp:                            # all cuts at once, lattice-last
        for name in ("_WINDOW_BYTES", "_RHO_BYTES", "_GATHER_BYTES"):
            mp.setattr(th, name, 1)
        ml = np.ascontiguousarray(np.moveaxis(m, 0, -1))
        got = th.pair_statistics_windows(ml[:6], ix[:9] % 6, iy[:9] % 6, spearman=mask[:9], lattice_last=True)
        small = th.pair_statistics_windows(m[:, :6], ix[:9] % 6, iy[:9] % 6, spearman=mask[:9])
    for lam in LAMS:
        same_stats(got[lam], small[lam])
        same_stats(small[lam], th.pair_statistics(m[:, :6], ix[:9] % 6, iy[:9] % 6, lam, spearman=mask[:9]))


def test_inputs_are_checked():
    m = smooth("test.leadlag.theta.inputs", (3,))
    empty = th.pair_statistics(m, np.zeros(0, dtype=int), np.zeros(0, dtype=int), 0.05)
    assert empty.theta_p.shape == (0,) and empty.evaluable.dtype == bool
    assert th.lag_correlations(m, [], np.zeros(0, dtype=int), 0.05, spearman=False)[0].shape == (11, 0)
    for bad in (dict(ix=[0, 3], iy=[1, 2]), dict(ix=[0], iy=[1, 2]), dict(ix=[-1], iy=[0]), dict(ix=[0.5], iy=[1])):
        with pytest.raises(ValueError):
            th.pair_statistics(m, bad["ix"], bad["iy"], 0.05)
    with pytest.raises(ValueError):
        th.pair_statistics(m[:2000], [0], [1], 0.05)
    with pytest.raises(ValueError):
        th.pair_statistics(m, [0], [1], 0.05, lattice_last=True)
    with pytest.raises(ValueError):
        th.pair_statistics(m[:, 0], [0], [0], 0.05)
    with pytest.raises(ValueError):
        th.pair_statistics_windows(m, [0], [1], (0.05, 0.05))
    with pytest.raises(ValueError):
        th.pair_statistics(m, [0], [1], 0.12)


# ----------------------------------------------------------------------------
# Delta_half
# ----------------------------------------------------------------------------


def test_delta_half():
    q = np.array([0.20, 0.55, np.nan, 0.80])
    ix, iy = np.array([0, 1, 0, 3]), np.array([1, 0, 2, 3])
    np.testing.assert_array_equal(th.delta_half(q, ix, iy), [0.55 - 0.20, 0.20 - 0.55, np.nan, 0.0])
    np.testing.assert_array_equal(th.delta_half(q, iy, ix)[:2], -th.delta_half(q, ix, iy)[:2])       # q_Y - q_X
    mono = np.array([True, False, True, True])
    np.testing.assert_array_equal(th.delta_half(q, ix, iy, monotone=mono), [np.nan, np.nan, np.nan, 0.0])
    halves = rng("test.leadlag.theta.dhalf").uniform(0, 1, (4, 6))
    d = th.delta_half(halves, ix, iy)
    assert d.shape == (4, 6)
    np.testing.assert_array_equal(d[0], halves[1] - halves[0])
    per_half = np.ones((4, 6), dtype=bool)
    per_half[1, 2] = False
    masked = th.delta_half(halves, ix, iy, monotone=per_half)
    assert np.isnan(masked[:2, 2]).all() and np.isfinite(masked).sum() == 22
    by_gene = th.delta_half(halves, ix, iy, monotone=mono)       # gene 1 is not monotone in any half
    assert np.isnan(by_gene[:2]).all()
    np.testing.assert_array_equal(by_gene[2:], d[2:])
    with pytest.raises(ValueError):
        th.delta_half(q, [0], [4])
    with pytest.raises(ValueError):
        th.delta_half(q, [0], [1], monotone=np.ones(3, dtype=bool))
