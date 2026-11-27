"""Truths of the lead-lag simulation: the truth curves of a gene and every truth of a focal pair.

Keys: ``sim.leadlag_truth`` (all of it but the DiD truth of the global test, which the design of that test builds
from :func:`asymmetry`), with ``sim.leadlag_mechanisms`` (the focal pairs, M_flat and M_ident), ``sim.leadlag_dgp``
and ``sim.leadlag_mimic`` (the time of a gene at u*; the library law), ``sim.leadlag_ofat`` (items 7 to 9: extra
zeros, a library law that depends on u*), ``sim.leadlag_methods`` (the bandwidth runs: h = 0.05 everywhere, 0.025
and 0.10 for M_flat, M_ident and M_unrel in the core), ``sim.leadlag_metrics`` (the truths that the tables read:
the targets of bias and RMSE, the smoothing bias), ``leadlag.theta_p``, ``leadlag.theta_s``,
``leadlag.secondary_estimands`` (E3 the peak lag, E4 Delta_half, E6 r_res), ``leadlag.monotonicity_class``,
``leadlag.half_rise_position`` and ``leadlag.placebo_details`` (iii) (the expected two-group curves).

Nothing here draws a dataset or reads a file.  What depends on the law of a design reaches the functions as a
:class:`Law`: the gene's time at the 402 points ``expect.U_STAR`` (u* = 0, the 400 bin centres, u* = 1), which is
tau = G^-1(u*), or u* itself for the focal genes of a mimic design, and the 20 equal-probability library classes
at each point (one row for a law that does not depend on u*).  The generator builds both.

**Truth curves of a gene.**  m*(u*) = E[log1p(1e4 Y / lib) | u*] at donor effect 0 at the 402 points
(:func:`truth_values`, the exact sums of ``sagmb.sim.leadlag.expect``).  The primary truth is the smoother of
``leadlag.curves`` at a bandwidth, with equal bin weights and no donor term, applied to the 400 centre values
(:func:`primary_curve`); the secondary truth is the linear interpolation of the 402 values (:func:`secondary_curve`);
both live on the 2,001-point lattice.  A truth curve that is constant over the 402 points is kept exactly constant
on the lattice (the smoother returns it only up to rounding).

**Truths of a pair** (:func:`pair_truth`; :class:`PairTruth`).  For each window in {0.05, 0.10, 0.20} and each
bandwidth run, on the primary truth curves: the unoriented asymmetry A*, rho*_P(0), s_true = sign(rho*_P(0)) (+1
at 0), theta_true = s_true A*, the same for the Spearman statistic with the orientation of theta_P, and the peak
lag; the same on the secondary curves, with their own orientation; once per pair and bandwidth the monotonicity
class and the half-rise position of both curves, Delta_half and r_res.  Ranks on truth curves use the tie
tolerance of the key (:data:`TIE_TOL`).  A procedure's interval is for s_hat A, so a table combines A* with the
s_hat of each dataset: A* and s_true are returned separately.  Three rules of the key set values that are not
evaluated numerically:

* M_ident: the target's truth curve is the TF's, and both theta truths are exactly 0, primary and secondary;
* P5: the secondary theta_S truth is 0 for M_ident in every design, and for a monotone link at delay 0 (M_aff and
  the Hill links) where the library law does not depend on u* (``PairTruth.p5``); elsewhere it is evaluated;
* M_flat: both theta truths are 0 by convention (``PairTruth.by_convention``), and ``PairTruth.rates_are_sizes``
  says whether its rejection rates of theta = 0 are sizes (the library law does not depend on u*: the truth
  curves are constant and H0_shuf holds) or call rates.  A pair of another mechanism with a constant truth curve
  has no correlation over lags and gets the same values.

A truth curve that varies can still be constant, to within the tie tolerance, on one of the shifted grids of a
window (a gene whose whole change lies at the very end of u*).  Its ranks there are one tie group, and what is
left of its values is below what the sums resolve, so the pair has no truth at that window: NaN for both
statistics and the peak lag (:func:`tied_grids`).

**Pools** (:func:`pool_truths`, :func:`lookup`).  The truths of the parameter sets of a design's focal pools are
arrays indexed by the set, so that a replicate reads the truths of its pairs by set index and nothing is computed
again per dataset.  :func:`bandwidth_runs` gives the bandwidth runs of each mechanism of a design.

**Curve-level statistics** (:func:`curve_statistics`, :func:`asymmetry`): the application definitions on any
truth curves and any list of (X-like, Y-like) genes, for the DiD truth of the global test.

**Two-group placebo** (:func:`two_group_truth`).  Unadjusted curves have the truth 0 (P3).  For donor-adjusted
curves the truth is theta_P of the mean, over 100 within-group reorderings, of the ``leadlag.curves`` curves of
the cell expectations E[x_i] (:func:`cell_expectation`: the count law summed, given the cell's log-rate and
library).  For fixed u and donors the donor-adjusted curve is linear in x, so the mean is its expectation over
the counts.

Cost on two threads (measured on made-up pools, other jobs running): the 21 focal pools of the core (1,050 pairs,
three windows, the bandwidth runs, r_res) in 11 to 14 s, of which r_res takes more than nine tenths (0.9 s
without it; 20 s on one thread); the pairs of a replicate are read from the pool truths in under 2 ms; the truth
curves and summaries of 4,000 ordering-type genes in 0.3 s; the two-group truth of a dataset of 7,900 cells and
100 pairs in about 1 s.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from typing import Mapping, Sequence

import numpy as np

from sagmb.leadlag import curves, theta
from sagmb.sim.leadlag import design, expect, shapes

WINDOWS = design.WINDOWS                    # the lag windows Lambda: 0.05, 0.10, 0.20
BANDWIDTHS = design.BANDWIDTHS              # 0.025, 0.05, 0.10
H = design.H                                # the bandwidth of every run unless a row names others
TIE_TOL = theta.TRUTH_TIE_TOL               # ranks on truth curves: ties below 1e-9 of the curve's range
N_REORDER = 100                             # within-group reorderings of the expected two-group curves
N_POINTS = expect.U_STAR.size               # 402: u* = 0, the 400 bin centres, u* = 1
P5_KINDS = ("affine", "hill")               # the monotone links; at delay 0 they are M_aff and the Hill links


# ----------------------------------------------------------------------------
# The law of a design, as the truths read it
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Law:
    """What a truth needs of a design's law (``sim.leadlag_truth``).

    ``library``: the library law at the 402 points ``expect.U_STAR`` as equal-probability classes
    (``expect.LibraryLaw``: one row of classes for a law that does not depend on u*, 402 rows otherwise; its
    ``zero_prob`` is the probability of an extra zero).  ``time`` (402,): the gene's time at those points,
    tau = G^-1(u*), or u* itself for the focal genes of a mimic design.  ``library_free``: the library law does
    not depend on u* (the core design and ofat1 to ofat7).
    """

    library: expect.LibraryLaw
    time: np.ndarray
    library_free: bool

    def at(self, time) -> "Law":
        """The same library law with another time map (the ordering genes of a mimic design follow tau(u*), its
        focal genes u*); the tables of the library law are shared."""
        return Law(self.library, _time(time), self.library_free)


def _time(time) -> np.ndarray:
    t = np.array(time, dtype=float)
    if t.shape != (N_POINTS,) or not np.all(np.isfinite(t)):
        raise ValueError(f"the time map needs {N_POINTS} finite values, one per point of expect.U_STAR")
    t.setflags(write=False)
    return t


def design_law(time, lib, zero_prob: float = 0.0, library_free: bool | None = None) -> Law:
    """The :class:`Law` of a design from the generator's arrays.

    ``time`` (402,): the gene's time at ``expect.U_STAR``.  ``lib``: the 20 library classes, shape (K,) for a law
    that does not depend on u* or (402, K) with one row per point, or an ``expect.LibraryLaw`` (``zero_prob`` is
    then not read).  ``library_free``: by default True for one row of classes, and for rows that are all equal,
    and False otherwise.
    """
    law = lib if isinstance(lib, expect.LibraryLaw) else expect.LibraryLaw(lib, zero_prob)
    if law.per_point and law.lib.shape[0] != N_POINTS:
        raise ValueError(f"a library law that depends on u* needs {N_POINTS} rows of classes")
    if library_free is None:
        library_free = not law.per_point or bool(np.all(law.lib == law.lib[0]))
    return Law(law, _time(time), bool(library_free))


# ----------------------------------------------------------------------------
# Truth curves of a gene
# ----------------------------------------------------------------------------


def _points(m) -> np.ndarray:
    m = np.asarray(m, dtype=float)
    if m.ndim == 0 or m.shape[0] != N_POINTS:
        raise ValueError(f"truth values need the {N_POINTS} points of expect.U_STAR on axis 0")
    return m


def truth_values(eta, law: Law, sd=0.0) -> np.ndarray:
    """m*(u*) = E[log1p(1e4 Y / lib) | u*] at donor effect 0 at the 402 points, for log-rates ``eta`` of shape
    (402,) or (402, G) at those points and the sd of each gene's cell fluctuation (a scalar or (G,)): the
    expectation over the count law, the fluctuation and the library classes of the point (``expect.truth_curve``).
    """
    return expect.truth_curve(_points(eta), law.library, sd)


def constant(m) -> np.ndarray:
    """True for truth values without variation over the 402 points (``curves.flat``): the truth curve of a flat
    gene where the library law does not depend on u*.  Shape: the trailing shape of ``m``."""
    return curves.flat(_points(m))


def _exactly_constant(out: np.ndarray, m: np.ndarray) -> np.ndarray:
    const = constant(m)
    if m.ndim == 1:
        if const:
            out[:] = m[0]
    elif const.any():
        out[:, const] = m[0][const]
    return out


def primary_curve(m, h: float = H) -> np.ndarray:
    """Primary truth m*_h on the lattice, (2001, ...) from truth values (402, ...): the ``leadlag.curves`` smoother
    at the bandwidth ``h`` with equal bin weights and no donor term, applied to the 400 centre values.  A constant
    truth stays exactly constant."""
    m = _points(m)
    return _exactly_constant(curves.truth_smoothed(m[1:-1], h), m)


def secondary_curve(m) -> np.ndarray:
    """Secondary truth on the lattice, (2001, ...) from truth values (402, ...): the linear interpolation of the
    402 values.  A constant truth stays exactly constant."""
    m = _points(m)
    return _exactly_constant(curves.truth_interpolated(m[1:-1], m[0], m[-1]), m)


def smoothed_centres(m, h: float = H) -> np.ndarray:
    """The primary truth at the 400 bin centres, (400, ...): the curve that the r_res truth subtracts."""
    return curves.truth_smoothed(_points(m)[1:-1], h, at_centres=True)


@dataclass(frozen=True)
class GeneTruth:
    """Truth curves of G genes.  ``m`` (402, G): the truth values at ``expect.U_STAR``; ``constant`` (G,): the
    truth does not vary.  The lattice curves are computed when asked for."""

    m: np.ndarray
    constant: np.ndarray

    def primary(self, h: float = H) -> np.ndarray:
        """The primary truth curves at the bandwidth ``h``, (2001, G)."""
        return primary_curve(self.m, h)

    def secondary(self) -> np.ndarray:
        """The secondary truth curves, (2001, G)."""
        return secondary_curve(self.m)

    def summaries(self, h: float | None = H) -> dict[str, np.ndarray]:
        """Class, isotonic R2 and half-rise position of the primary curves at ``h`` (of the secondary curves with
        ``h=None``): the dictionary of ``curves.curve_features``, arrays (G,)."""
        return curves.curve_features(self.secondary() if h is None else self.primary(h))


def gene_truth(genes: shapes.Genes, law: Law, sd=0.0) -> GeneTruth:
    """Truth curves of genes with log-rate a + b phi(time): ordering-type genes, pool genes and late targets
    (``sd`` = 0) or TFs (``sd`` = ``shapes.SIGMA_EPS``, their eps_i)."""
    m = truth_values(genes.eta(law.time), law, sd)
    return GeneTruth(m=m, constant=constant(m))


# ----------------------------------------------------------------------------
# The application definitions on truth curves
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class CurveStats:
    """Statistics of pairs of truth curves; arrays (pairs, windows, *batch), ``constant`` (pairs, *batch).

    ``a_p`` and ``a_s``: the unoriented asymmetries of rho_P and rho_S; ``rho0``: rho_P(0); ``s``: its sign, +1 at
    0; ``theta_p`` = s a_p and ``theta_s`` = s a_s; ``peak_lag`` with ``at_boundary``.  ``constant``: a curve of
    the pair does not vary; its correlations do not exist, the four asymmetry values are 0 by the convention of
    M_flat and ``rho0``, ``s`` and ``peak_lag`` are NaN.  The asymmetries and the peak lag are NaN at a window
    where a curve of the pair varies but is tied on one of the grids of the window (:func:`tied_grids`).
    """

    windows: tuple[float, ...]
    a_p: np.ndarray
    rho0: np.ndarray
    s: np.ndarray
    theta_p: np.ndarray
    a_s: np.ndarray
    theta_s: np.ndarray
    peak_lag: np.ndarray
    at_boundary: np.ndarray
    constant: np.ndarray


def _trail(a: np.ndarray, ndim: int) -> np.ndarray:
    return a.reshape(a.shape + (1,) * (ndim - a.ndim))


def tied_grids(m, genes, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Whether a truth curve is constant, to within the tie tolerance, on a grid of the window ``lam``.

    ``m``: lattice curves (2001, genes, *batch); ``genes``: the gene indices to look at.  Returns (some, centre),
    boolean arrays (len(genes), *batch): the 101 values on one of the shifted grids u_g + tau/2, tau in T (the
    same grids serve u_g - tau/2), and those on the grid u_g itself, form one tie group under the rule of the
    key (sorted values that are equal, or closer than 1e-9 times the range of the lattice curve, are ties).  Such
    values have no rank variance, and their differences are below what the sums of the truth resolve, so the
    curve has no correlation there.  A curve that does not vary at all is tied on every grid.
    """
    m = np.asarray(m, dtype=float)
    genes = np.asarray(genes, dtype=np.int64)
    win = theta.window(lam)
    used, inverse = np.unique(genes, return_inverse=True)
    some = np.zeros((used.size,) + m.shape[2:], dtype=bool)
    centre = some.copy()
    for i in range(0, used.size, 256):
        c = m[:, used[i:i + 256]]                                      # (2001, g, *batch)
        tol = TIE_TOL * (c.max(axis=0) - c.min(axis=0))
        v = c[win.index_y]                                             # (lags, 101, g, *batch)
        spread = v.max(axis=1) - v.min(axis=1)
        tied = spread == 0.0
        maybe = ~tied & (spread < (theta.N_GRID - 1) * tol)            # a chain of 100 steps below the tolerance
        if maybe.any():
            gaps = np.diff(np.sort(np.moveaxis(v, 1, -1)[maybe], axis=-1), axis=-1).max(axis=-1)
            tied[maybe] = gaps < np.broadcast_to(tol, spread.shape)[maybe]
        some[i:i + 256], centre[i:i + 256] = tied.any(axis=0), tied[win.n_half]
    return some[inverse], centre[inverse]


def curve_statistics(m, ix, iy, windows: Sequence[float] = WINDOWS, *, m_y=None,
                     spearman: bool = True) -> CurveStats:
    """theta_P, theta_S, the orientation and the peak lag of ``leadlag.theta_p``, ``leadlag.theta_s`` and
    ``leadlag.secondary_estimands`` on truth curves, with the tie tolerance of ``sim.leadlag_truth``.

    ``m``: lattice curves (2001, genes) or (2001, genes, *batch); ``ix``, ``iy``: gene indices of X and Y;
    ``m_y``: the curves that ``iy`` indexes when they are not ``m``.  ``spearman=False`` leaves the two Spearman
    values NaN.  A pair with a constant curve gets 0 for its asymmetries (see :class:`CurveStats`).  A pair with a
    curve that varies but is tied on a grid of a window (:func:`tied_grids`) has no asymmetry and no peak lag at
    that window (NaN, for both statistics), and no orientation when the grid u_g itself is tied.
    """
    ix, iy = np.asarray(ix), np.asarray(iy)
    windows = tuple(float(w) for w in windows)
    res = theta.pair_statistics_windows(m, ix, iy, windows, spearman=spearman, tie_tol=TIE_TOL, m_y=m_y)
    per = [res[theta.window(lam).lam] for lam in windows]
    names = ("a_p", "rho0", "s", "theta_p", "a_s", "theta_s", "peak_lag", "at_boundary")
    out = {k: np.stack([getattr(p, k) for p in per], axis=1) for k in names}
    mx = np.asarray(m, dtype=float)
    my = mx if m_y is None else np.asarray(m_y, dtype=float)
    nd = max(mx.ndim, my.ndim) - 1                                    # pairs and batch axes
    shape = out["a_p"].shape
    tied = [(tied_grids(mx, ix, lam), tied_grids(my, iy, lam)) for lam in windows]
    some = np.stack([_trail(x[0], nd) | _trail(y[0], nd) for x, y in tied], axis=1)
    centre = np.stack([_trail(x[1], nd) | _trail(y[1], nd) for x, y in tied], axis=1)
    for k in ("a_p", "theta_p", "a_s", "theta_s", "peak_lag"):
        out[k] = np.where(np.broadcast_to(some, shape), np.nan, out[k])
    out["at_boundary"] = out["at_boundary"] & ~np.broadcast_to(some, shape)
    for k in ("rho0", "s"):
        out[k] = np.where(np.broadcast_to(centre, shape), np.nan, out[k])
    const = _trail(curves.flat(mx)[ix], nd) | _trail(curves.flat(my)[iy], nd)
    if const.any():
        where = np.broadcast_to(const[:, None], shape)
        for k in ("a_p", "theta_p") + (("a_s", "theta_s") if spearman else ()):
            out[k] = np.where(where, 0.0, out[k])
    return CurveStats(windows=windows, constant=const, **out)


def asymmetry(m, ix, iy, lam=WINDOWS, *, m_y=None, constant: float = 0.0) -> np.ndarray:
    """The unoriented truth asymmetry A* of rho_P for any list of (X-like, Y-like) truth curves.

    ``m``: lattice truth curves (2001, genes) (the primary curves of a dataset's genes, or any others); ``ix``,
    ``iy``: gene indices of the X-like gene (a TF or a decoy) and the Y-like gene (a target or a control);
    ``m_y``: the curves of ``iy`` when they are not ``m``.  ``lam``: one window, giving (pairs,), or several,
    giving (pairs, windows).  ``constant``: the value of a pair with a constant truth curve (0, the convention of
    M_flat; NaN leaves such a pair without a value).  The DiD truth of the global test is the statistic of
    ``leadlag.m10`` on these values with the dataset's orientations.
    """
    one = np.ndim(lam) == 0
    st = curve_statistics(m, ix, iy, (lam,) if one else lam, m_y=m_y, spearman=False)
    a = st.a_p
    if constant != 0.0 and st.constant.any():
        a = np.where(np.broadcast_to(st.constant[:, None], a.shape), constant, a)
    return a[:, 0] if one else a


# ----------------------------------------------------------------------------
# Focal pairs
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class FocalSets:
    """Parameter sets of P focal pairs of one mechanism, as ``shapes.focal_eta`` takes them: the TFs ``tf``
    (``shapes.Genes`` of length P), the targets' ``a_y`` and ``amp_y`` (b_Y, or the floor c_Y of a Hill or kinetic
    link; not read for M_ident) and, for M_unrel, the targets' own shapes ``shape_y``.  Pair j is TF set j with
    target set j."""

    mechanism: str
    tf: shapes.Genes
    a_y: np.ndarray | None = None
    amp_y: np.ndarray | None = None
    shape_y: shapes.Shapes | None = None

    def __post_init__(self):
        object.__setattr__(self, "mechanism", shapes.mechanism(self.mechanism).name)
        for name in ("a_y", "amp_y"):
            v = getattr(self, name)
            if v is not None:
                v = np.atleast_1d(np.asarray(v, dtype=float))
                if v.shape != (len(self.tf),):
                    raise ValueError(f"{name} needs one value per pair")
                object.__setattr__(self, name, v)
        if self.shape_y is not None and len(self.shape_y) != len(self.tf):
            raise ValueError("shape_y needs one shape per pair")
        kind = self.mech.kind
        if (kind != "ident" and self.a_y is None) or (kind not in ("ident", "flat") and self.amp_y is None):
            raise ValueError(f"{self.mechanism} needs the targets' parameters (a_y and, unless flat, amp_y)")
        if kind == "unrelated" and self.shape_y is None:
            raise ValueError("M_unrel needs the targets' own shapes (shape_y)")

    def __len__(self) -> int:
        return len(self.tf)

    def __getitem__(self, index) -> "FocalSets":
        i = np.atleast_1d(np.asarray(index))

        def take(v):
            return None if v is None else v[i]

        return FocalSets(self.mechanism, self.tf[i], take(self.a_y), take(self.amp_y), take(self.shape_y))

    @property
    def mech(self) -> shapes.Mechanism:
        return shapes.MECHANISMS[self.mechanism]

    def eta(self, time) -> tuple[np.ndarray, np.ndarray]:
        """Noise-free log-rates (eta_X, eta_Y) at the times ``time``, each ``time.shape + (P,)``."""
        return shapes.focal_eta(self.mechanism, self.tf, time, self.a_y, self.amp_y, self.shape_y)


def pair_values(sets: FocalSets, law: Law) -> tuple[np.ndarray, np.ndarray]:
    """Truth values (m*_X, m*_Y) of the pairs at the 402 points, each (402, P).  The M_ident target takes the
    TF's values (``sim.leadlag_mechanisms``: m*_Y = m*_X)."""
    mech = sets.mech
    eta_x, eta_y = sets.eta(law.time)
    m_x = truth_values(eta_x, law, float(shapes.fluctuation_sd(mech.coef_x)))
    if mech.kind == "ident":
        return m_x, m_x.copy()
    return m_x, truth_values(eta_y, law, float(shapes.fluctuation_sd(mech.coef_y)))


_PWH = ("a_p", "rho0", "s", "theta_p", "a_s", "theta_s", "peak_lag", "at_boundary")
_PW = ("a_p_sec", "s_sec", "theta_p_sec", "a_s_sec", "theta_s_sec", "peak_lag_sec")
_PH = ("cls_x", "cls_y", "iso_r2_x", "iso_r2_y", "q_x", "q_y", "delta_half", "r_res", "computed")
_P = ("mechanism", "cls_x_sec", "cls_y_sec", "q_x_sec", "q_y_sec", "delta_half_sec", "constant_x", "constant_y",
      "by_convention", "is_flat", "rates_are_sizes", "p5")
_CURVES = ("m_x", "m_y")


@dataclass(frozen=True)
class PairTruth:
    """Truths of P focal pairs.  W = ``len(windows)``, H = ``len(bandwidths)``.

    Primary truth, arrays (P, W, H), on the smoothed truth curves of each bandwidth run: ``a_p`` (A*, the
    unoriented asymmetry of rho*_P), ``rho0`` (rho*_P(0)), ``s`` (s_true: +1.0 or -1.0, NaN where a truth curve
    is constant), ``theta_p`` (theta_true = s_true A*), ``a_s`` and ``theta_s`` (the Spearman statistic,
    unoriented and with s_true), ``peak_lag`` (with s_true; NaN where undefined) and ``at_boundary``.

    Secondary truth, arrays (P, W), on the interpolated truth values: ``a_p_sec``, ``s_sec`` (the sign of its own
    rho_P(0)), ``theta_p_sec``, ``a_s_sec``, ``theta_s_sec``, ``peak_lag_sec``.

    Once per pair and bandwidth, arrays (P, H): ``cls_x``, ``cls_y`` (class codes of ``sagmb.leadlag.curves``:
    monotone 1, landmark 0, undefined -1) with ``iso_r2_x``, ``iso_r2_y``; ``q_x``, ``q_y`` (half-rise positions,
    NaN where undefined); ``delta_half`` = q_y - q_x for every pair, whatever its classes; ``r_res`` (NaN when
    not asked for); ``computed``: the bandwidth run exists for the pair (False only after :func:`lookup` joined
    pools with different runs).  On the secondary curves, arrays (P,): ``cls_x_sec``, ``cls_y_sec``, ``q_x_sec``,
    ``q_y_sec``, ``delta_half_sec``.

    Flags, arrays (P,): ``mechanism`` (names); ``constant_x``, ``constant_y`` (the truth curve does not vary);
    ``by_convention`` (the theta truths are 0 by the convention of M_flat: an M_flat pair, or a pair with a
    constant truth curve); ``is_flat`` (an M_flat pair); ``rates_are_sizes`` (an M_flat pair under a library law
    that does not depend on u*: its rejection rates of theta = 0 are sizes and its interval rates non-coverage
    of 0; False for an M_flat pair whose rates are call rates, and for every other mechanism); ``p5`` (the
    secondary theta_S truth is 0 by P5 and was not evaluated).

    Truth values, arrays (402, P): ``m_x``, ``m_y`` at ``expect.U_STAR``.

    A theta or peak-lag value is NaN where a correlation over the lag set does not exist on the truth curves: a
    curve that varies, but is constant to within the tie tolerance on one of the shifted grids of the window
    (:func:`tied_grids`: an M_unrel target whose own shape lies at the very end of u*; mostly on the secondary
    curves and at the bandwidth 0.025).  Such a pair has no truth at that window, for either statistic; its
    orientation is NaN as well when the grid u_g itself is tied.
    """

    windows: tuple[float, ...]
    bandwidths: tuple[float, ...]
    a_p: np.ndarray
    rho0: np.ndarray
    s: np.ndarray
    theta_p: np.ndarray
    a_s: np.ndarray
    theta_s: np.ndarray
    peak_lag: np.ndarray
    at_boundary: np.ndarray
    a_p_sec: np.ndarray
    s_sec: np.ndarray
    theta_p_sec: np.ndarray
    a_s_sec: np.ndarray
    theta_s_sec: np.ndarray
    peak_lag_sec: np.ndarray
    cls_x: np.ndarray
    cls_y: np.ndarray
    iso_r2_x: np.ndarray
    iso_r2_y: np.ndarray
    q_x: np.ndarray
    q_y: np.ndarray
    delta_half: np.ndarray
    r_res: np.ndarray
    computed: np.ndarray
    mechanism: np.ndarray
    cls_x_sec: np.ndarray
    cls_y_sec: np.ndarray
    q_x_sec: np.ndarray
    q_y_sec: np.ndarray
    delta_half_sec: np.ndarray
    constant_x: np.ndarray
    constant_y: np.ndarray
    by_convention: np.ndarray
    is_flat: np.ndarray
    rates_are_sizes: np.ndarray
    p5: np.ndarray
    m_x: np.ndarray
    m_y: np.ndarray

    def __len__(self) -> int:
        return self.mechanism.size

    def window_index(self, lam: float) -> int:
        return self.windows.index(theta.window(lam).lam)

    def bandwidth_index(self, h: float) -> int:
        return self.bandwidths.index(float(h))

    def at(self, name: str, lam: float | None = None, h: float = H) -> np.ndarray:
        """The (P,) values of a field: at the window ``lam`` and the bandwidth ``h`` for a field (P, W, H), at
        ``lam`` for a secondary field (P, W), at ``h`` for a field (P, H)."""
        v = getattr(self, name)
        if name in _PW:
            return v[:, self.window_index(lam)]
        if name in _PH:
            return v[:, self.bandwidth_index(h)]
        return v[:, self.window_index(lam), self.bandwidth_index(h)] if name in _PWH else v

    @property
    def both_monotone(self) -> np.ndarray:
        """(P, H): both primary truth curves are of monotone class, the pairs for which E4 defines Delta_half.
        The half-rise position of a truth curve that returns to its starting level (a pulse) is the first lattice
        point at half of a net change near 0, and carries no information."""
        return (self.cls_x == curves.MONOTONE) & (self.cls_y == curves.MONOTONE)

    def smoothing_bias(self, name: str) -> np.ndarray:
        """Primary minus secondary truth of ``theta_p``, ``theta_s``, ``a_p``, ``a_s`` or ``peak_lag`` (P, W, H),
        or of ``delta_half`` (P, H)."""
        return getattr(self, name) - getattr(self, name + "_sec")[..., None]

    def take(self, index) -> "PairTruth":
        """The truths of the pairs ``index`` (set indices of a pool), in that order."""
        i = np.atleast_1d(np.asarray(index))
        kw = {k: getattr(self, k)[i] for k in _PWH + _PW + _PH + _P}
        kw.update({k: getattr(self, k)[:, i] for k in _CURVES})
        return PairTruth(windows=self.windows, bandwidths=self.bandwidths, **kw)

    @staticmethod
    def concat(parts: Sequence["PairTruth"]) -> "PairTruth":
        """One :class:`PairTruth` of the pairs of several, in order.  The windows must agree; the bandwidths are
        the union, and a pair without a run has NaN there (class -1, flags False, ``computed`` False)."""
        parts = list(parts)
        if not parts:
            raise ValueError("nothing to join")
        windows = parts[0].windows
        if any(p.windows != windows for p in parts):
            raise ValueError("the parts have different windows")
        hs = tuple(sorted({h for p in parts for h in p.bandwidths}))

        def widen(p: PairTruth, name: str) -> np.ndarray:
            v = getattr(p, name)
            if p.bandwidths == hs:
                return v
            fill = False if v.dtype == bool else (curves.UNDEFINED if v.dtype.kind == "i" else np.nan)
            out = np.full(v.shape[:-1] + (len(hs),), fill, dtype=v.dtype)
            out[..., [hs.index(h) for h in p.bandwidths]] = v
            return out

        kw = {k: np.concatenate([widen(p, k) for p in parts], axis=0) for k in _PWH + _PH}
        kw.update({k: np.concatenate([getattr(p, k) for p in parts], axis=0) for k in _PW + _P})
        kw.update({k: np.concatenate([getattr(p, k) for p in parts], axis=1) for k in _CURVES})
        return PairTruth(windows=windows, bandwidths=hs, **kw)

    def arrays(self) -> dict[str, np.ndarray]:
        """Every field as an array, for ``numpy.savez``; :meth:`from_arrays` reads it back."""
        out = {f.name: np.asarray(getattr(self, f.name)) for f in fields(self)}
        out["mechanism"] = out["mechanism"].astype(str)
        return out

    @staticmethod
    def from_arrays(arrays: Mapping[str, np.ndarray]) -> "PairTruth":
        kw = {f.name: np.asarray(arrays[f.name]) for f in fields(PairTruth)}
        kw["windows"] = tuple(float(v) for v in kw["windows"])
        kw["bandwidths"] = tuple(float(v) for v in kw["bandwidths"])
        return PairTruth(**kw)


def _zero(st: dict, where: np.ndarray, names: Sequence[str]) -> None:
    """Set the fields ``names`` to exactly 0 for the pairs ``where`` (a (P,) mask; pairs on axis 0)."""
    if where.any():
        for k in names:
            st[k] = np.where(_trail(where, st[k].ndim), 0.0, st[k])


def pair_truth(sets: FocalSets, law: Law, *, bandwidths: Sequence[float] = (H,),
               windows: Sequence[float] = WINDOWS, r_res: bool = True, threads: int = 1) -> PairTruth:
    """Every truth of the focal pairs ``sets`` under the law ``law`` (``sim.leadlag_truth``).

    ``bandwidths``: the bandwidth runs (:func:`bandwidth_runs`); ``windows``: the lag windows; ``r_res``: whether
    the r_res truth is computed (it takes most of the time; the mimic designs do not estimate r_res);
    ``threads``: threads of the r_res sums (the result does not depend on it).
    """
    mech = sets.mech
    P = len(sets)
    hs = tuple(sorted({float(h) for h in bandwidths}))
    windows = tuple(theta.window(w).lam for w in windows)
    eta_x, eta_y = sets.eta(law.time)
    m_x, m_y = pair_values(sets, law)
    m = np.concatenate([m_x, m_y], axis=1)                       # genes: X of pair j at j, Y at P + j
    ix, iy = np.arange(P), P + np.arange(P)
    const = constant(m)
    const_x, const_y = const[:P], const[P:]
    is_flat = np.full(P, mech.kind == "flat")
    convention = is_flat | const_x | const_y
    ident = np.full(P, mech.kind == "ident")
    p5 = ident | np.full(P, bool(law.library_free and mech.kind in P5_KINDS and mech.lag == 0.0))

    primary = np.stack([primary_curve(m, h) for h in hs], axis=-1)           # (2001, 2P, H)
    secondary = secondary_curve(m)                                           # (2001, 2P)
    st = dict(vars(curve_statistics(primary, ix, iy, windows)))
    st2 = dict(vars(curve_statistics(secondary, ix, iy, windows)))
    thetas = ("a_p", "theta_p", "a_s", "theta_s")
    _zero(st, convention | ident, thetas)
    _zero(st2, convention | ident, thetas)
    _zero(st2, p5, ("a_s", "theta_s"))

    f1, f2 = curves.curve_features(primary), curves.curve_features(secondary)
    res = np.full((P, len(hs)), np.nan)
    if r_res:
        expect.table()
        law.library.tables()
        cx = np.stack([smoothed_centres(m_x, h) for h in hs], axis=-1)       # (400, P, H)
        cy = np.stack([smoothed_centres(m_y, h) for h in hs], axis=-1)
        ex, ey = np.ascontiguousarray(eta_x.T), np.ascontiguousarray(eta_y.T)

        def one(job: tuple[int, int]) -> float:
            p, k = job
            return expect.r_res(ex[p], ey[p], law.library, mech.coef_x, mech.coef_y, cx[:, p, k], cy[:, p, k])

        jobs = [(p, k) for p in range(P) for k in range(len(hs))]
        if threads > 1 and len(jobs) > 1:
            with ThreadPoolExecutor(int(threads)) as pool:
                values = list(pool.map(one, jobs))
        else:
            values = [one(j) for j in jobs]
        res = np.array(values).reshape(P, len(hs))

    return PairTruth(
        windows=windows, bandwidths=hs,
        **{k: st[k] for k in _PWH},
        a_p_sec=st2["a_p"], s_sec=st2["s"], theta_p_sec=st2["theta_p"], a_s_sec=st2["a_s"],
        theta_s_sec=st2["theta_s"], peak_lag_sec=st2["peak_lag"],
        cls_x=f1["cls"][ix], cls_y=f1["cls"][iy], iso_r2_x=f1["iso_r2"][ix], iso_r2_y=f1["iso_r2"][iy],
        q_x=f1["q"][ix], q_y=f1["q"][iy], delta_half=theta.delta_half(f1["q"], ix, iy), r_res=res,
        computed=np.ones((P, len(hs)), dtype=bool), mechanism=np.full(P, mech.name),
        cls_x_sec=f2["cls"][ix], cls_y_sec=f2["cls"][iy], q_x_sec=f2["q"][ix], q_y_sec=f2["q"][iy],
        delta_half_sec=theta.delta_half(f2["q"], ix, iy), constant_x=const_x, constant_y=const_y,
        by_convention=convention, is_flat=is_flat, rates_are_sizes=is_flat & bool(law.library_free), p5=p5,
        m_x=m_x, m_y=m_y)


# ----------------------------------------------------------------------------
# Pools
# ----------------------------------------------------------------------------


def bandwidth_runs(name) -> dict[str, tuple[float, ...]]:
    """The bandwidth runs of each mechanism of a design (``sim.leadlag_methods``): h = 0.05 for every mechanism,
    and the bandwidths of every method row of the design that runs on the mechanism (in the core 0.025 and 0.10
    for M_flat, M_ident and M_unrel)."""
    d = design.design(name)
    out = {}
    for mech in design.mechanisms(d):
        hs = {float(design.H)}
        for row in design.methods(d):
            if not row.mechanisms or mech in row.mechanisms:
                hs.update(float(h) for h in row.bandwidths)
        out[mech] = tuple(sorted(hs))
    return out


def pool_truths(pools: Mapping[object, FocalSets], law: Law, *, bandwidths=(H,),
                windows: Sequence[float] = WINDOWS, r_res: bool = True, threads: int = 1) -> dict:
    """The truths of whole parameter pools: ``{key: PairTruth}`` with arrays indexed by the set of the pool.

    ``pools``: the focal pools of a design, each the :class:`FocalSets` of one mechanism (TF set j with target
    set j), under any keys; :func:`lookup` reads the keys (profile, mechanism), with the profile '' for M_flat.
    ``law``: the law of the design for its focal genes.  ``bandwidths``: the runs of every pool, or a mapping
    from the mechanism name to its runs (:func:`bandwidth_runs`).  A design that uses the sets of another design
    calls this with its own law.
    """
    out = {}
    for key, sets in pools.items():
        hs = bandwidths[sets.mechanism] if isinstance(bandwidths, Mapping) else bandwidths
        out[key] = pair_truth(sets, law, bandwidths=hs, windows=windows, r_res=r_res, threads=threads)
    return out


def lookup(truths: Mapping[tuple[str, str], PairTruth], pairs) -> PairTruth:
    """The truths of a dataset's focal pairs, in the order of ``pairs``.

    ``truths``: the pool truths under the keys (profile, mechanism); ``pairs``: the pair layout of the replicate
    (``design.pairs``: objects with ``profile``, ``mechanism``, ``tf_set`` and ``target_set``).  A pair reads its
    pool at its set index.
    """
    parts, key, index = [], None, []

    def flush() -> None:
        if index:
            parts.append(truths[key].take(index))

    for p in pairs:
        if p.tf_set != p.target_set:
            raise ValueError("a pool pairs TF set j with target set j: the pair has two different set indices")
        k = (p.profile, p.mechanism)
        if k != key:
            flush()
            key, index = k, []
        index.append(p.target_set)
    flush()
    return PairTruth.concat(parts)


# ----------------------------------------------------------------------------
# Two-group placebo
# ----------------------------------------------------------------------------


def cell_expectation(eta, lib, *, sd=0.0, zero_prob: float = 0.0) -> np.ndarray:
    """E[x_i] of each cell and gene over the count law, x = log1p(1e4 Y / lib_i), Y ~ NB(mean lib_i exp(eta_ig),
    size 5) with extra zeros of probability ``zero_prob``.

    ``eta`` (cells, genes) or (cells,): the log-rate of the gene in the cell, i.e. its noise-free log-rate at the
    cell's time plus the donor effect of the cell's donor and plus the cell's drawn fluctuation
    (coef[0] eps_i + coef[1] eps'_i), which makes the expectation conditional on every latent draw of the cell.
    ``lib`` (cells,): the cell's library.  ``sd`` (a scalar or (genes,)): the sd of a fluctuation that is not in
    ``eta`` and is integrated out by 8-node Gauss-Hermite quadrature (0: none).
    """
    eta = np.asarray(eta, dtype=float)
    lib = np.asarray(lib, dtype=float)
    if lib.ndim != 1 or eta.shape[0] != lib.size:
        raise ValueError("eta needs the cells on axis 0 and lib one value per cell")
    L = np.ascontiguousarray(np.broadcast_to(lib.reshape((-1,) + (1,) * (eta.ndim - 1)), eta.shape))
    sd = np.asarray(sd, dtype=float)
    if not np.any(sd > 0):
        return expect.moments(L * np.exp(eta), L, zero_prob)[0]
    out = np.zeros(eta.shape)
    for z, w in zip(*expect.gauss_hermite()):
        out += w * expect.moments(L * np.exp(eta + sd * z), L, zero_prob)[0]
    return out


def two_group_orders(rng: np.random.Generator, root, n_orders: int = N_REORDER) -> np.ndarray:
    """Within-group reorderings of the two-group placebo, (cells, n_orders): in each column the root-state cells
    (``root``, a boolean mask) come first and the other cells after, each group in uniformly random order, and
    u = (position + 1/2) / n is the quantile time of that order (``leadlag.placebo_orderings``).  Each
    reordering takes two permutations from ``rng``, the root-state cells first."""
    root = np.asarray(root, dtype=bool)
    n = root.size
    a, b = np.flatnonzero(root), np.flatnonzero(~root)
    out = np.empty((n, int(n_orders)))
    pos = (np.arange(n) + 0.5) / n
    for k in range(int(n_orders)):
        out[np.concatenate([rng.permutation(a), rng.permutation(b)]), k] = pos
    return out


def two_group_curves(orders, donor, X, h: float = H, *, adjusted: bool = True) -> np.ndarray:
    """The mean over the reorderings ``orders`` (cells, K) of the ``leadlag.curves`` curves of the columns of
    ``X`` (cells x genes, dense or scipy sparse): (2001, genes).  With the cell expectations E[x_i] as ``X`` these
    are the expected two-group curves of a simulated dataset; with the observed x they are the mean curves of
    ``leadlag.placebo_details`` (iii)."""
    orders = np.asarray(orders, dtype=float)
    if orders.ndim != 2 or orders.shape[1] == 0:
        raise ValueError("orders must be cells x reorderings")
    run = curves.Run(orders[:, 0], donor, h, adjust=adjusted)
    total = run.fit(X).m
    for k in range(1, orders.shape[1]):
        total += run.reorder(orders[:, k]).fit(X).m
    return total / orders.shape[1]


@dataclass(frozen=True)
class TwoGroupTruth:
    """Truth of the two-group placebo of a dataset; arrays (pairs, windows).  ``a_p``: the unoriented asymmetry
    of rho_P of the expected curves; ``rho0``; ``s``: its orientation (NaN where it has none); ``theta_p`` = s
    a_p.  ``curves``: the expected curves (2001, genes), None for unadjusted curves, whose truth is 0 (P3)."""

    windows: tuple[float, ...]
    adjusted: bool
    a_p: np.ndarray
    rho0: np.ndarray
    s: np.ndarray
    theta_p: np.ndarray
    curves: np.ndarray | None


def two_group_truth(rng: np.random.Generator | None, expected, root, donor, ix, iy, *, h: float = H,
                    windows: Sequence[float] = WINDOWS, n_orders: int = N_REORDER, adjusted: bool = True,
                    orders=None) -> TwoGroupTruth:
    """The truth of the two-group placebo of a simulated dataset (``sim.leadlag_truth``).

    Donor-adjusted curves: theta_P of the mean, over ``n_orders`` within-group reorderings drawn from ``rng``
    (:func:`two_group_orders`), of the curves of the cell expectations ``expected`` (cells x genes,
    :func:`cell_expectation`), for the pairs ``ix``, ``iy`` (gene indices of the TF and the target), at each
    window.  ``root`` (cells,): the root-state mask; ``donor`` (cells,): donor codes.  ``orders`` (cells, K):
    reorderings drawn before (``rng`` and ``root`` are then not read), so that the observed x can be passed
    through the same reorderings.  Unadjusted curves (``adjusted=False``): the truth is 0 and nothing is drawn.
    """
    windows = tuple(theta.window(w).lam for w in windows)
    ix, iy = np.asarray(ix), np.asarray(iy)
    if not adjusted:
        zero = np.zeros((ix.size, len(windows)))
        nan = np.full(zero.shape, np.nan)
        return TwoGroupTruth(windows, False, zero, nan, nan.copy(), zero.copy(), None)
    if orders is None:
        orders = two_group_orders(rng, root, n_orders)
    mean = two_group_curves(orders, donor, expected, h, adjusted=True)
    st = curve_statistics(mean, ix, iy, windows, spearman=False)
    return TwoGroupTruth(windows, True, st.a_p, st.rho0, st.s, st.theta_p, mean)
