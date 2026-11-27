"""Generator of the lead-lag simulation: cells and donors, libraries, mimic cells, parameter pools and counts.

Keys followed:

* ``sim.leadlag_dgp``: the time law tau_i = F^-1(Phi(Phi^-1(U_i) + kappa z_d)) with z_d = Phi^-1((d - 1/2)/D), the
  donor shift kappa set by bisection on the mean Cramer's V of donor x decile of u* over 20 seeded datasets, the
  marginal CDF G of tau and its inverse, u* = (midrank(tau) - 1/2)/n (:class:`TimeLaw`, :func:`calibrate_kappa`,
  :func:`draw_cells`); the log-normal library; the ordering genes with (detection, R2_t) copied from the E_extra
  pool of the lineage, their shapes and their joint calibration (:func:`build_params`); donor effects
  N(0, 0.3^2) per gene and donor; counts NB(mean lib exp(eta + gamma + coupling), size 5), sparse int32, generated
  in memory and never written (:func:`dataset`, :func:`generate`, :func:`nb_counts`); the reuse of parameter sets
  between designs;
* ``sim.leadlag_mechanisms``: 50 TF sets per profile and 50 target sets per (profile, mechanism) with the marginal
  targets of each design family, the cell fluctuation eps (one draw per focal pair and cell) and eps' (M_ident),
  the donor-effect exceptions of M_flat (the formulas are those of ``sagmb.sim.leadlag.shapes``);
* ``sim.leadlag_core``, ``sim.leadlag_ofat``: the geometry of the core and the one changed factor of each
  one-factor design: uniform density, sparse window (a mixture: 0.25% of the mass uniform on (0.35, 0.55), the
  rest Beta(0.6, 1.6) outside it), n, D, the target V, the focal detection, extra zeros, the depth trend
  log lib = log L_med + beta (u* - 1/2) + N(0, sigma^2), and the compositional trend (lib_nondom = (1 - f) lib_all
  with f linear in u*; the dataset carries both libraries);
* ``sim.leadlag_mimic``: n cells over the lineage's donors by largest remainder, each a copy of (u, lib) of a real
  cell of its donor drawn with replacement, u* = u + N(0, 0.002^2) reflected into (0, 1), tau = the lineage's
  quantile function of the DPT at u*; ordering genes on tau, focal genes on u* (:func:`draw_mimic_cells`);
* ``sim.leadlag_root``: pseudo-states root = quantile time of tau below q_root, terminal = above 1 - q_term, with
  the lineage's shares (:func:`pseudo_states`);
* ``sim.leadlag_truth``: the library law at u* as 20 equal-probability classes per design and the time of a gene
  at u* (:func:`library_classes`, :func:`law`); the truths themselves are computed elsewhere;
* ``sim.leadlag_m10``: only the core geometry and the core's ordering genes (``build_params('m10', ...)``,
  :func:`draw_cells`, :func:`eta_blocks`, :func:`nb_counts`);
* ``sim.leadlag_tier2``: the parameter changes core_n10000, mimic_AT2_AT1 and fullmimic_mono_macro;
* ``sim.leadlag_streams``: ``<design>.calib``, ``.genes``, ``.focal``, the dataset label and its suffix ``.cells``.

Design quantities (N_L, D_L, n_O, the pseudo-state shares, rho_lib, the non-library fractions, L_med, s_lib, the
gene pools) come from ``sagmb.sim.leadlag.inputs``; the functions take one lineage of it.

Order of the draws (every function that draws takes a ``numpy.random.Generator``; only :func:`design_kappa`,
:func:`build_params` and :func:`dataset` build one, from the labels of ``sagmb.sim.leadlag.design``):

* ``<design>.calib`` (:func:`calibrate_kappa`): one array of 20 x n uniforms, dataset after dataset; the same
  array serves every step of the bisection.
* ``<design>.genes`` (:func:`build_params`): n_O indices into the E_extra pool, then the n_O ordering shapes (four
  uniforms each, ``shapes.draw_ordering_shapes``); the shape of a gene that turns out flat is drawn and dropped.
* ``<design>.focal``: for each profile (sigmoid, pulse) the TF shapes of its sets and, in a design whose focal
  marginals come from the lineage, the indices of the sets into the screened TFs; then for each profile and each
  mechanism of the design in the order of ``design.MECHANISMS`` (M_ident draws nothing): the indices into the
  screened E2 targets (lineage marginals only), and for M_unrel the ordering-type shapes of the targets; last
  M_flat: the indices of its TF sets, then of its target sets (lineage marginals only).
* dataset label (:func:`draw_cells`, :func:`generate`): n uniforms U_i (cells in donor order), n standard normals
  of the library, the donor effects (genes x donors, genes in column order, those of M_flat drawn and set to 0),
  eps (pairs x cells, pair after pair), eps' (the M_ident pairs x cells), then the counts gene after gene in
  column order (each gene over the cells), and in the zero-inflated design one uniform per gene and cell, in the
  same order, after all counts.  A mimic design skips the first two; its cells come from ``<dataset>.cells``
  (:func:`draw_mimic_cells`): the real cells of each donor in donor order (``integers``), then n standard normals
  of the noise of u*.

Gene columns of a dataset: the ordering genes, then the focal genes in pair order, each TF before its target
(``design.Pair.tf_gene``, ``target_gene`` within the focal block).
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

import numpy as np
import scipy.sparse as sp
from scipy import stats

from sagmb import common
from sagmb.sim.leadlag import design as dsg
from sagmb.sim.leadlag import expect, inputs, shapes

N_DECILES = 10                      # deciles of u* in the Cramer's V of donor x decile
KAPPA_DATASETS = 20                 # seeded datasets of the kappa bisection (sim.leadlag_dgp)
KAPPA_BRACKET = (0.0, 8.0)          # bracket of the bisection
KAPPA_STEPS = 30                    # halvings; kappa is the midpoint of the last interval
QUANTILE_STEPS = 100                # halvings of the inverse of G on the normal-score scale
MIMIC_NOISE = 0.002                 # sd of the noise of u* in a mimic design (sim.leadlag_mimic)
LIBRARY_WINDOW = 0.01               # the lineage's cells with u within this of u* give its library law there
N_CLASSES = expect.N_CLASSES
TOLERANCE = expect.TOLERANCE        # of |R2 - r| and |detection - p| (sim.leadlag_dgp)
SIZE = expect.SIZE                  # NB size
BLOCK_ELEMENTS = 4_000_000          # cells x genes of one block of count draws (memory only: no draw depends on it)
FLAT_PROFILE = ""                   # the profile of the M_flat pools (design.Pair.profile of an M_flat pair)
PARAMS_DIR = "params"

ROLE_ORDERING, ROLE_TF, ROLE_TARGET, ROLE_POOL = 0, 1, 2, 3
ROLE_NAMES = ("ordering", "focal_tf", "focal_target", "pool")


def _lineage(inp, d: dsg.Design) -> inputs.Lineage:
    """The lineage of a design from the inputs (an ``inputs.Inputs`` or the lineage itself, with its arrays)."""
    lin = inp[d.lineage] if isinstance(inp, inputs.Inputs) else inp
    if not isinstance(lin, inputs.Lineage) or lin.lineage != d.lineage:
        raise ValueError(f"{d.name} needs the inputs of the lineage {d.lineage} with their arrays")
    return lin


# ----------------------------------------------------------------------------
# The time law
# ----------------------------------------------------------------------------

_BETA = stats.beta(*dsg.BETA)


class Density:
    """The design density of tau on [0, 1] and its CDF F: 'beta' (Beta(0.6, 1.6)), 'uniform', or 'sparse_window'
    (weight 0.0025 on U(0.35, 0.55) and 0.9975 on Beta(0.6, 1.6) restricted to the outside of that window).

    ``cdf`` and ``sf`` (1 - F), ``ppf`` and ``isf`` (the inverses of the two); the upper tail goes through ``sf``
    and ``isf`` so that a time near 1 keeps its precision.
    """

    def __init__(self, kind: str):
        if kind not in ("beta", "uniform", "sparse_window"):
            raise ValueError(f"no density {kind!r}")
        self.kind = kind
        lo, hi = dsg.SPARSE_WINDOW
        below, above = float(_BETA.cdf(lo)), float(_BETA.sf(hi))
        rest = 1.0 - dsg.SPARSE_SHARE
        self._lo, self._hi, self._share = lo, hi, dsg.SPARSE_SHARE
        self._scale = (below + above) / rest            # Beta mass per unit of F outside the window
        self._p_lo = below / self._scale                # F at the lower edge of the window
        self._q_hi = above / self._scale                # 1 - F at its upper edge

    def cdf(self, t) -> np.ndarray:
        t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
        if self.kind == "beta":
            return _BETA.cdf(t)
        if self.kind == "uniform":
            return t
        inside = self._p_lo + self._share * (np.clip(t, self._lo, self._hi) - self._lo) / (self._hi - self._lo)
        return np.where(t < self._lo, _BETA.cdf(t) / self._scale,
                        np.where(t > self._hi, 1.0 - _BETA.sf(t) / self._scale, inside))

    def sf(self, t) -> np.ndarray:
        t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
        if self.kind == "beta":
            return _BETA.sf(t)
        if self.kind == "uniform":
            return 1.0 - t
        inside = self._q_hi + self._share * (self._hi - np.clip(t, self._lo, self._hi)) / (self._hi - self._lo)
        return np.where(t > self._hi, _BETA.sf(t) / self._scale,
                        np.where(t < self._lo, 1.0 - _BETA.cdf(t) / self._scale, inside))

    def ppf(self, p) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if self.kind == "beta":
            return _BETA.ppf(p)
        if self.kind == "uniform":
            return p.copy()
        inside = self._lo + (self._hi - self._lo) * np.clip((p - self._p_lo) / self._share, 0.0, 1.0)
        return np.where(p < self._p_lo, _BETA.ppf(np.minimum(p, self._p_lo) * self._scale),
                        np.where(p > self._p_lo + self._share,
                                 _BETA.isf(np.clip(1.0 - p, 0.0, self._q_hi) * self._scale), inside))

    def isf(self, q) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        if self.kind == "beta":
            return _BETA.isf(q)
        if self.kind == "uniform":
            return 1.0 - q
        inside = self._hi - (self._hi - self._lo) * np.clip((q - self._q_hi) / self._share, 0.0, 1.0)
        return np.where(q < self._q_hi, _BETA.isf(np.minimum(q, self._q_hi) * self._scale),
                        np.where(q > self._q_hi + self._share,
                                 _BETA.ppf(np.clip(1.0 - q, 0.0, self._p_lo) * self._scale), inside))


def donor_scores(n_donors: int) -> np.ndarray:
    """z_d = Phi^-1((d - 1/2)/D) for d = 1..D, by donor code 0..D-1 (0 for a single donor)."""
    return stats.norm.ppf((np.arange(int(n_donors)) + 0.5) / int(n_donors))


def equal_donors(n: int, n_donors: int) -> np.ndarray:
    """Donor codes of n cells in D donors of equal size, cells in donor order (a remainder goes one cell each to
    the first donors)."""
    return np.repeat(np.arange(int(n_donors)), inputs.largest_remainder([1] * int(n_donors), int(n)))


@dataclass(frozen=True)
class TimeLaw:
    """The law of tau in a design that draws it (``sim.leadlag_dgp``): tau = F^-1(Phi(Phi^-1(U) + kappa z_d)) for a
    cell of donor d, U ~ U(0, 1), with D donors of equal size.

    ``density``: the design density ('beta', 'uniform', 'sparse_window'); ``donors``: D; ``kappa``: the donor
    shift.  :meth:`cdf` is the marginal CDF G(t) = (1/D) sum_d Phi(Phi^-1(F(t)) - kappa z_d) and :meth:`quantile`
    its inverse, the time of a gene at u*.
    """
    density: str
    donors: int
    kappa: float = 0.0

    @property
    def F(self) -> Density:
        return Density(self.density)

    @property
    def z(self) -> np.ndarray:
        return donor_scores(self.donors)

    def score(self, t) -> np.ndarray:
        """Phi^-1(F(t)): the normal score of a time (-inf at 0, +inf at 1)."""
        F = self.F
        c = F.cdf(t)
        return np.where(c <= 0.5, stats.norm.ppf(c), stats.norm.isf(F.sf(t)))

    def from_score(self, v) -> np.ndarray:
        """F^-1(Phi(v)): the time of a normal score."""
        F = self.F
        v = np.asarray(v, dtype=float)
        return np.where(v <= 0.0, F.ppf(stats.norm.cdf(v)), F.isf(stats.norm.sf(v)))

    def tau(self, uniform, donor) -> np.ndarray:
        """The latent times of cells with uniforms ``uniform`` and donor codes ``donor``."""
        donor = np.asarray(donor, dtype=np.int64)
        return self.from_score(stats.norm.ppf(np.asarray(uniform, dtype=float)) + self.kappa * self.z[donor])

    def cdf(self, t, donor: int | None = None) -> np.ndarray:
        """G(t), the marginal CDF of tau over the donors; with ``donor`` the CDF of tau in that donor."""
        shifted = self.score(t)[..., None] - self.kappa * (self.z if donor is None else self.z[[int(donor)]])
        return stats.norm.cdf(shifted).mean(axis=-1)

    def quantile(self, u) -> np.ndarray:
        """G^-1(u): tau at the latent quantile time u* = u (0 at 0 and 1 at 1).  Bisection on the normal-score
        scale, where G is (1/D) sum_d Phi(v - kappa z_d); the upper half is solved on 1 - G."""
        u = np.asarray(u, dtype=float)
        F = self.F
        if self.kappa == 0.0 or self.donors == 1:
            out = np.where(u <= 0.5, F.ppf(u), F.isf(1.0 - u))
        else:
            shift = self.kappa * self.z
            span = 40.0 + float(np.abs(shift).max())
            lo, hi = np.full(u.shape, -span), np.full(u.shape, span)
            lower = u <= 0.5
            for _ in range(QUANTILE_STEPS):
                mid = 0.5 * (lo + hi)
                arg = mid[..., None] - shift
                below = np.where(lower, stats.norm.cdf(arg).mean(axis=-1) < u,
                                 stats.norm.sf(arg).mean(axis=-1) > 1.0 - u)
                lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
            out = self.from_score(0.5 * (lo + hi))
        return np.where(u <= 0.0, 0.0, np.where(u >= 1.0, 1.0, out))


def time_law(name, kappa: float = 0.0) -> TimeLaw:
    """The time law of a design that draws tau from its density, at the donor shift ``kappa``."""
    d = dsg.design(name)
    if d.density == "lineage":
        raise ValueError(f"{d.name} copies its cells from the lineage: it has no time law")
    return TimeLaw(d.density, int(d.donors), float(kappa))


def quantile_time(t) -> np.ndarray:
    """u = (midrank(t) - 1/2)/n (``sim.leadlag_dgp``: the latent quantile time u* of tau)."""
    t = np.asarray(t, dtype=float)
    return (stats.rankdata(t, method="average") - 0.5) / t.size


def cramers_v(donor, u, donors: int | None = None) -> float:
    """Cramer's V, without bias correction, of donor x decile of ``u`` (decile = min(int(10 u), 9)); NaN with
    fewer than two occupied donors or deciles."""
    donor = np.asarray(donor, dtype=np.int64)
    D = int(donor.max()) + 1 if donors is None else int(donors)
    decile = np.minimum((np.asarray(u, dtype=float) * N_DECILES).astype(np.int64), N_DECILES - 1)
    tab = np.bincount(donor * N_DECILES + decile, minlength=D * N_DECILES).reshape(D, N_DECILES).astype(float)
    tab = tab[tab.sum(axis=1) > 0][:, tab.sum(axis=0) > 0]
    k = min(tab.shape) - 1
    if k < 1:
        return math.nan
    total = tab.sum()
    expected = np.outer(tab.sum(axis=1), tab.sum(axis=0)) / total
    return float(math.sqrt(((tab - expected) ** 2 / expected).sum() / (total * k)))


def mean_cramers_v(kappa: float, scores: np.ndarray, donor: np.ndarray, z: np.ndarray) -> float:
    """The mean over datasets (rows of ``scores`` = Phi^-1(U)) of Cramer's V of donor x decile of u* at a donor
    shift.  u* is the quantile time of tau, and tau is an increasing function of the shifted score, so the
    density of the design does not enter."""
    D = z.size
    return float(np.mean([cramers_v(donor, quantile_time(s + kappa * z[donor]), D) for s in scores]))


def calibrate_kappa(n: int, donors: int, target: float, rng: np.random.Generator, datasets: int = KAPPA_DATASETS,
                    bracket: tuple[float, float] = KAPPA_BRACKET, steps: int = KAPPA_STEPS) -> tuple[float, float]:
    """kappa of a design of ``n`` cells in ``donors`` equal donors: the donor shift at which the mean Cramer's V of
    donor x decile of u* over ``datasets`` seeded datasets equals ``target`` (``sim.leadlag_dgp``).

    One array of datasets x n uniforms is drawn and kept for every step; ``steps`` halvings of ``bracket``; kappa
    is the midpoint of the last interval.  Returns (kappa, the mean V at kappa).
    """
    donor, z = equal_donors(n, donors), donor_scores(donors)
    scores = stats.norm.ppf(rng.random((int(datasets), int(n))))
    lo, hi = (float(x) for x in bracket)
    for _ in range(int(steps)):
        mid = 0.5 * (lo + hi)
        if mean_cramers_v(mid, scores, donor, z) < target:
            lo = mid
        else:
            hi = mid
    kappa = 0.5 * (lo + hi)
    return kappa, mean_cramers_v(kappa, scores, donor, z)


def design_kappa(name) -> tuple[float, float]:
    """(kappa, achieved mean V) of a design on its stream ``sim.leadlag.<design>.calib``; (0, NaN) where the design
    has one donor or copies its cells from the lineage."""
    d = dsg.design(name)
    if not d.calibrates_kappa:
        return 0.0, math.nan
    return calibrate_kappa(d.n, d.donors, float(d.cramers_v), common.rng(dsg.design_stream(d, "calib")))


# ----------------------------------------------------------------------------
# Pseudo-states and libraries
# ----------------------------------------------------------------------------


def pseudo_states(tau, q_root: float, q_term: float) -> tuple[np.ndarray, np.ndarray]:
    """(root, terminal) masks of ``sim.leadlag_root``: the cells whose tau is below the q_root quantile of the
    dataset's tau and those above its (1 - q_term) quantile, read on the quantile time of tau
    (midrank - 1/2)/n with strict inequalities, so that the root state holds n q_root cells to the nearest cell."""
    q = quantile_time(tau)
    return q < q_root, q > 1.0 - q_term


def depth_trend(lin: inputs.Scalars) -> tuple[float, float]:
    """(beta, sigma) of ofat8: beta = sqrt(12) s_lib rho_lib and sigma = s_lib sqrt(1 - rho_lib^2), so that
    log lib = log L_med + beta (u* - 1/2) + N(0, sigma^2) has sd s_lib and correlation rho_lib with u*."""
    return math.sqrt(12.0) * lin.s_lib * lin.rho_lib, lin.s_lib * math.sqrt(1.0 - lin.rho_lib ** 2)


def nonlibrary_share(lin: inputs.Scalars, u) -> np.ndarray:
    """f(u*) of ofat9: the share of the all-gene library outside the library genes, linear in u* from the
    root state's non-library fraction to the terminal state's."""
    return lin.f_nonlib_root + (lin.f_nonlib_term - lin.f_nonlib_root) * np.asarray(u, dtype=float)


def draw_library(name, lin: inputs.Scalars, u_star, z) -> tuple[np.ndarray, np.ndarray | None]:
    """(lib, lib_all) of the cells of a design that draws its libraries, from standard normals ``z``.

    'lognormal': log lib = log L_med + s_lib z.  'depth_trend' (ofat8): log lib = log L_med + beta (u* - 1/2) +
    sigma z.  'compositional' (ofat9): the core's lib_i gives the all-gene library lib_all = lib_i / (1 - f_bar)
    and lib = lib_nondom = (1 - f_i) lib_all, with f_i = f(u*_i) and f_bar its mean over the cells.  ``lib_all``
    is None except in ofat9.
    """
    d = dsg.design(name)
    u_star, z = np.asarray(u_star, dtype=float), np.asarray(z, dtype=float)
    if d.library == "lognormal":
        return np.exp(lin.log_L_med + lin.s_lib * z), None
    if d.library == "depth_trend":
        beta, sigma = depth_trend(lin)
        return np.exp(lin.log_L_med + beta * (u_star - 0.5) + sigma * z), None
    if d.library == "compositional":
        f = nonlibrary_share(lin, u_star)
        lib_all = np.exp(lin.log_L_med + lin.s_lib * z) / (1.0 - f.mean())
        return (1.0 - f) * lib_all, lib_all
    raise ValueError(f"{d.name} copies its libraries from the lineage")


def lineage_library_classes(lin: inputs.Lineage, u, n_classes: int = N_CLASSES,
                            window: float = LIBRARY_WINDOW) -> np.ndarray:
    """The library law of a lineage at the points ``u``, shape ``u.shape + (K,)``: the libraries of the lineage's
    cells with |u_cell - u| <= ``window`` (cut at 0 and 1), sorted and cut into K classes of equal probability
    under their empirical law; a class is represented by exp of the mean of log lib over it.  When the number of
    cells is not a multiple of K a cell at a cut belongs to both classes in proportion (for a multiple of K these
    are K groups of equal count)."""
    u = np.asarray(u, dtype=float)
    order = np.argsort(lin.cell_u, kind="stable")
    cell_u, log_lib = lin.cell_u[order], np.log(lin.cell_lib[order])
    out = np.empty(u.shape + (int(n_classes),))
    edges = np.arange(n_classes + 1) / n_classes
    for i in np.ndindex(u.shape):
        lo = np.searchsorted(cell_u, u[i] - window, side="left")
        hi = np.searchsorted(cell_u, u[i] + window, side="right")
        m = hi - lo
        if m < 1:
            raise ValueError(f"{lin.lineage}: no cell with u within {window} of {u[i]}")
        s = np.sort(log_lib[lo:hi])
        cum = np.concatenate([[0.0], np.cumsum(s)])
        x = edges * m                                   # class k holds the sorted positions [x_k, x_k+1)
        j = np.minimum(x.astype(np.int64), m - 1)
        integral = cum[j] + (x - j) * s[j]
        out[i] = np.exp(np.diff(integral) * n_classes / m)
    return out


def library_classes(name, lin: inputs.Scalars, u=expect.U_STAR, n_classes: int = N_CLASSES) -> np.ndarray:
    """The 20 equal-probability library classes of a design (``sim.leadlag_truth``): shape (K,) where the law does
    not depend on u* (the core law), else ``u.shape + (K,)``: the law at each point of ``u`` (ofat8: the normal
    law around log L_med + beta (u* - 1/2); ofat9: lib_nondom, the core law times (1 - f(u*)) / (1 - f_bar); a
    mimic design: :func:`lineage_library_classes`)."""
    d = dsg.design(name)
    if d.library == "lognormal":
        return expect.normal_library_classes(lin.log_L_med, lin.s_lib, n_classes)
    u = np.asarray(u, dtype=float)
    if d.library == "depth_trend":
        beta, sigma = depth_trend(lin)
        return expect.normal_library_classes(lin.log_L_med + beta * (u - 0.5), sigma, n_classes)
    if d.library == "compositional":
        f_bar = float(nonlibrary_share(lin, 0.5))
        return expect.normal_library_classes(lin.log_L_med + np.log((1.0 - nonlibrary_share(lin, u)) / (1.0 - f_bar)),
                                             lin.s_lib, n_classes)
    return lineage_library_classes(lin, u, n_classes)


@dataclass(frozen=True, eq=False)
class Law:
    """What the exact expectations need of a design, at the points ``u`` of u* (default ``expect.U_STAR``: 0, the
    400 bin centres, 1): ``tau`` (T,), the time of an ordering gene at u* (G^-1(u*), or the lineage's DPT quantile
    function); ``focal`` (T,), the time of the focal profiles (tau, or u* itself in a mimic design); ``library``,
    the library law at the points with the extra zeros of the design; ``kappa``."""
    design: str
    u: np.ndarray
    tau: np.ndarray
    focal: np.ndarray
    library: expect.LibraryLaw
    kappa: float

    @property
    def zero_prob(self) -> float:
        return self.library.zero_prob

    @property
    def classes(self) -> np.ndarray:
        """The class libraries at each point, (T, K)."""
        return self.library.class_lib(self.u.size)


def law(name, lin: inputs.Scalars, kappa: float = 0.0, u=expect.U_STAR) -> Law:
    """The law of a design at the points ``u`` (``sim.leadlag_truth``: 'A gene's time at u* is tau = G^-1(u*) ...;
    in the mimic designs it is u* for the focal genes and the mimic's tau(u*) for the ordering genes')."""
    d = dsg.design(name)
    u = np.asarray(u, dtype=float)
    tau = lin.dpt_quantile(u) if d.density == "lineage" else time_law(d, kappa).quantile(u)
    library = expect.LibraryLaw(library_classes(d, lin, u), zero_prob=d.zero_inflation)
    return Law(d.name, u, tau, u.copy() if d.focal_time == "u_star" else tau, library, float(kappa))


# ----------------------------------------------------------------------------
# Cells
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Cells:
    """The cells of a dataset, (n,) each: latent time ``tau``, latent quantile time ``u_star``, donor codes
    ``donor`` (0..``donors`` - 1), the library ``lib`` (lib_nondom), the pseudo-state masks ``root`` and
    ``terminal``; ``lib_all`` the all-gene library (ofat9, else None); ``source`` the position of the copied real
    cell in the lineage's cell arrays (mimic designs, else None)."""
    tau: np.ndarray
    u_star: np.ndarray
    donor: np.ndarray
    donors: int
    lib: np.ndarray
    root: np.ndarray
    terminal: np.ndarray
    lib_all: np.ndarray | None = None
    source: np.ndarray | None = None

    @property
    def n(self) -> int:
        return self.tau.size


def draw_cells(name, lin: inputs.Scalars, kappa: float, rng: np.random.Generator, n: int | None = None) -> Cells:
    """The cells of a design of the core geometry (core, one-factor, M10, core_n10000): ``n`` cells (default the
    design's) in D donors of equal size, cells in donor order.  Draws: n uniforms U_i, then n standard normals of
    the library.  tau from the time law at ``kappa``; u* = (midrank(tau) - 1/2)/n; libraries by
    :func:`draw_library`; pseudo-states by :func:`pseudo_states` with the lineage's shares."""
    d = dsg.design(name)
    n = int(d.n if n is None else n)
    donor = equal_donors(n, d.donors)
    uniform, z = rng.random(n), rng.standard_normal(n)
    tau = time_law(d, kappa).tau(uniform, donor)
    u_star = quantile_time(tau)
    lib, lib_all = draw_library(d, lin, u_star, z)
    root, terminal = pseudo_states(tau, lin.q_root, lin.q_term)
    return Cells(tau, u_star, donor, int(d.donors), lib, root, terminal, lib_all)


def reflect(x) -> np.ndarray:
    """``x`` reflected into [0, 1] at 0 and at 1 (as often as needed)."""
    y = np.mod(np.asarray(x, dtype=float), 2.0)
    return np.where(y > 1.0, 2.0 - y, y)


def draw_mimic_cells(name, lin: inputs.Lineage, rng: np.random.Generator, n: int | None = None) -> Cells:
    """The cells of a mimic design (``sim.leadlag_mimic``): ``n`` cells (default round(N_L / 4, -2), or N_L in a
    full-size design) over the lineage's donors by largest remainder, cells in donor order; each copies (u, lib)
    of a real cell of its donor drawn with replacement; u* = u + N(0, 0.002^2) reflected into (0, 1); tau = the
    lineage's quantile function of the scaled DPT at u*.  Draws: per donor in code order the positions of its
    copied cells (``integers``), then n standard normals of the noise."""
    d = dsg.design(name)
    n = int(dsg.n_cells(d, lin.N_L) if n is None else n)
    alloc = lin.allocation(n)
    source = np.concatenate([lin.donor_cells(k)[rng.integers(0, int(lin.N_d[k]), int(alloc[k]))]
                             for k in range(lin.D_L)])
    u_star = reflect(lin.cell_u[source] + MIMIC_NOISE * rng.standard_normal(n))
    tau = lin.dpt_quantile(u_star)
    root, terminal = pseudo_states(tau, lin.q_root, lin.q_term)
    return Cells(tau, u_star, np.repeat(np.arange(lin.D_L), alloc), int(lin.D_L), lin.cell_lib[source].copy(), root,
                 terminal, None, source)


# ----------------------------------------------------------------------------
# Parameter pools
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Pool:
    """A set of G calibrated genes.

    ``kind``: 'gene' (eta = a + amp phi(t) with its own shape: the ordering genes and the TF sets) or 'target' (a
    focal target, whose log-rate needs the TF set of the same index: ``Params.focal_eta``).  ``a`` and ``amp``
    (b, or the floor c of a Hill or kinetic target), (G,).  ``shape``: the gene's own shape (flat entries where it
    has none: a flat gene, and a target driven by its TF; an M_unrel target has its own; an M_ident target holds
    the TF's).  ``p``, ``r``: the detection and R2 targets (r NaN for M_flat); ``source``: the position in the
    lineage pool whose (detect_frac, r2_t) the gene copies (-1: none).  ``detection``, ``r2``: what the parameters
    achieve under the law of the design that holds the pool; ``flat`` and ``at_bound`` (b = 10 or c = 0.05): the
    flags of the calibration.  ``link``: 'affine' or 'floor'.  ``calibrated``: the pool was calibrated under this
    design's law (the tolerance applies); False for a set taken unchanged from another design.  ``truth``: the
    truth curve m*(u*) at the points of the law, (T, G), or None (the ordering genes: :func:`ordering_truth`).
    """
    kind: str
    a: np.ndarray
    amp: np.ndarray
    shape: shapes.Shapes
    p: np.ndarray
    r: np.ndarray
    source: np.ndarray
    detection: np.ndarray
    r2: np.ndarray
    flat: np.ndarray
    at_bound: np.ndarray
    link: str = "affine"
    calibrated: bool = True
    truth: np.ndarray | None = None

    def __len__(self) -> int:
        return self.a.size

    @property
    def genes(self) -> shapes.Genes:
        """The genes of a pool of kind 'gene' as ``shapes.Genes`` (a, b, shape)."""
        if self.kind != "gene":
            raise ValueError("a target set has no log-rate of its own: use Params.focal_eta")
        return shapes.Genes(self.a, self.amp, self.shape)

    @property
    def detection_error(self) -> np.ndarray:
        return np.abs(self.detection - self.p)

    @property
    def r2_error(self) -> np.ndarray:
        """|R2 - r|, NaN where the gene has no R2 target."""
        return np.abs(self.r2 - self.r)

    def outside(self, tolerance: float = TOLERANCE) -> np.ndarray:
        """Per gene: an achieved value misses its target by more than the tolerance (the R2 of a flat gene and of
        a gene at a bound is not held against it)."""
        free = ~self.flat & ~self.at_bound & np.isfinite(self.r)
        return (self.detection_error > tolerance) | (free & (self.r2_error > tolerance))

    def summary(self, tolerance: float = TOLERANCE) -> dict:
        """Counts and largest errors of the pool, as the JSON beside a parameter file holds them.  The largest R2
        error is over the genes that are neither flat nor at a bound; the counts outside the tolerance are given
        only for a pool calibrated under this design's law (None for a set taken from another design, which is
        held to no tolerance)."""
        free = ~self.flat & ~self.at_bound & np.isfinite(self.r)
        r2_error = self.r2_error[free]
        own = bool(self.calibrated)
        return {"genes": len(self), "calibrated": own, "flat": int(self.flat.sum()),
                "at_bound": int(self.at_bound.sum()),
                "outside_detection": int((self.detection_error > tolerance).sum()) if own else None,
                "outside_r2": int((r2_error > tolerance).sum()) if own else None,
                "max_detection_error": float(self.detection_error.max()) if len(self) else 0.0,
                "max_r2_error": float(r2_error.max()) if r2_error.size else 0.0}


def _key(profile: str) -> str:
    return profile if profile else "flat"


@dataclass(frozen=True, eq=False)
class Params:
    """The parameter sets of a design under its own law.

    ``design``; ``sets``: the design whose sets these are (``Design.params``); ``lineage``; ``n_sets``: sets per
    focal pool (50); ``kappa`` and ``cramers_v`` (the achieved mean V; 0 and NaN without a kappa); ``ordering``:
    the n_O ordering genes; ``tf``: profile -> TF pool ('' for M_flat); ``target``: (profile, mechanism) -> target
    pool (('', 'M_flat') for M_flat); ``more`` (name -> pool; a name is letters, digits and '_') and ``extra``
    (name -> array): further pools and arrays that a module built on this one keeps in the same file;
    ``seconds``: wall time of the steps of :func:`build_params`.
    """
    design: str
    sets: str
    lineage: str
    n_sets: int
    kappa: float
    cramers_v: float
    ordering: Pool
    tf: Mapping[str, Pool] = field(default_factory=dict)
    target: Mapping[tuple[str, str], Pool] = field(default_factory=dict)
    more: Mapping[str, Pool] = field(default_factory=dict)
    extra: Mapping[str, np.ndarray] = field(default_factory=dict)
    seconds: Mapping[str, float] = field(default_factory=dict)

    def pools(self) -> dict[str, Pool]:
        """Every pool by its name in the file: 'ordering', 'tf.<profile>', 'target.<profile>.<mechanism>' (the
        profile of M_flat is written 'flat') and 'more.<name>'."""
        out = {"ordering": self.ordering}
        out.update({f"tf.{_key(p)}": pool for p, pool in self.tf.items()})
        out.update({f"target.{_key(p)}.{m}": pool for (p, m), pool in self.target.items()})
        out.update({f"more.{name}": pool for name, pool in self.more.items()})
        return out

    def tf_pool(self, profile: str) -> Pool:
        if profile not in self.tf:
            raise KeyError(f"{self.design} has no TF sets of the profile {profile!r}")
        return self.tf[profile]

    def target_pool(self, profile: str, mechanism: str) -> Pool:
        if (profile, mechanism) not in self.target:
            raise KeyError(f"{self.design} has no target sets of ({profile!r}, {mechanism!r})")
        return self.target[(profile, mechanism)]

    def focal_eta(self, mechanism: str, profile: str, t, tf_sets=None, target_sets=None
                  ) -> tuple[np.ndarray, np.ndarray]:
        """Noise-free log-rates (eta_X, eta_Y) of focal pairs of one mechanism and profile ('' for M_flat) at the
        times ``t`` of the focal profiles, each ``t.shape + (S,)``: pair s takes the TF set ``tf_sets[s]`` and the
        target set ``target_sets[s]`` (default: every set with the set of its own index).  The fluctuation terms
        ``shapes.mechanism(mechanism).coef_x`` and ``coef_y`` and the donor effects are not included."""
        return focal_eta(mechanism, self.tf_pool(profile), self.target_pool(profile, mechanism), t, tf_sets,
                         target_sets)

    def focal_args(self, profile: str, mechanism: str, tf_sets=None, target_sets=None) -> dict:
        """The parameter sets of focal pairs of one (profile, mechanism) as the arguments of
        ``shapes.focal_eta`` (:func:`focal_args`): ``mechanism``, ``tf``, ``a_y``, ``amp_y``, ``shape_y``."""
        return focal_args(mechanism, self.tf_pool(profile), self.target_pool(profile, mechanism), tf_sets,
                          target_sets)

    def report(self, tolerance: float = TOLERANCE) -> dict:
        """The record written beside the parameter file: the achieved errors against the tolerance and the counts
        at a bound, per pool and in total over the pools calibrated under this design's law.
        ``outside_tolerance`` counts sets: a set that misses its detection target and its R2 target is one set
        (``Pool.outside``); the two kinds of miss are counted apart in the summary of each pool."""
        every = self.pools()
        pools = {name: pool.summary(tolerance) for name, pool in every.items()}
        own = [s for s in pools.values() if s["calibrated"]]
        outside = sum(int(pool.outside(tolerance).sum()) for pool in every.values() if pool.calibrated)
        return {"design": self.design, "sets": self.sets, "lineage": self.lineage, "n_sets": int(self.n_sets),
                "tolerance": tolerance, "kappa": float(self.kappa),
                "cramers_v": None if math.isnan(self.cramers_v) else float(self.cramers_v),
                "cramers_v_target": dsg.design(self.design).cramers_v,
                "calibrated_genes": int(sum(s["genes"] for s in own)),
                "at_bound": int(sum(s["at_bound"] for s in own)),
                "outside_tolerance": int(outside),
                "pools": pools, "seconds": {k: round(float(v), 3) for k, v in self.seconds.items()}}


def _focal_eta(mechanism: str, tf: shapes.Genes, a_y, amp_y, shape_y: shapes.Shapes, t
               ) -> tuple[np.ndarray, np.ndarray]:
    m = shapes.mechanism(mechanism)
    return shapes.focal_eta(m, tf, t, a_y=a_y, amp_y=amp_y, shape_y=shape_y if m.kind == "unrelated" else None)


def focal_args(mechanism: str, tf: Pool, target: Pool, tf_sets=None, target_sets=None) -> dict:
    """The parameter sets of pairs of one mechanism as the arguments of ``shapes.focal_eta``: ``mechanism``,
    ``tf`` (``shapes.Genes``), ``a_y``, ``amp_y`` and ``shape_y`` (the targets' own shapes for M_unrel, else
    None).  Pair s takes the set ``tf_sets[s]`` of the TF pool and the set ``target_sets[s]`` of the target pool
    (default: every TF set with the target set of its own index)."""
    i = np.arange(len(tf)) if tf_sets is None else np.asarray(tf_sets, dtype=np.int64)
    j = i if target_sets is None else np.asarray(target_sets, dtype=np.int64)
    m = shapes.mechanism(mechanism)
    return {"mechanism": m.name, "tf": tf.genes[i], "a_y": target.a[j], "amp_y": target.amp[j],
            "shape_y": target.shape[j] if m.kind == "unrelated" else None}


def focal_eta(mechanism: str, tf: Pool, target: Pool, t, tf_sets=None, target_sets=None
              ) -> tuple[np.ndarray, np.ndarray]:
    """Noise-free log-rates (eta_X, eta_Y) of pairs of one mechanism at the times ``t``, each ``t.shape + (S,)``
    (the sets as in :func:`focal_args`)."""
    args = focal_args(mechanism, tf, target, tf_sets, target_sets)
    return shapes.focal_eta(args.pop("mechanism"), args.pop("tf"), t, **args)


def _achieved(eta: np.ndarray, library: expect.LibraryLaw, sd) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(detection, R2, truth curve) of genes with log-rates ``eta`` (T, G) under a library law."""
    m, m2 = expect.moments_curve(eta, library, sd)
    return expect.detection(eta, library, sd), expect.r2_from_moments(m, m2), m


@dataclass(frozen=True, eq=False)
class _Spec:
    """What is fixed of a pool before its calibration: the shapes, the targets and their source."""
    shape: shapes.Shapes
    p: np.ndarray
    r: np.ndarray
    source: np.ndarray


def _spec(shape: shapes.Shapes, p, r, source=None) -> _Spec:
    n = len(shape)
    return _Spec(shape, np.broadcast_to(np.asarray(p, dtype=float), (n,)).copy(),
                 np.broadcast_to(np.asarray(r, dtype=float), (n,)).copy(),
                 np.full(n, -1, dtype=np.int64) if source is None else np.asarray(source, dtype=np.int64))


def gene_pool(shape: shapes.Shapes, p, r, lw: Law, time, sd: float = 0.0, source=None, threads: int = 2,
              truth: bool = True) -> Pool:
    """Calibrate genes with log-rate a + b phi(time) under a law and evaluate them: ordering-type genes
    (``sd`` = 0, ``time`` = ``lw.tau``) or TF sets (``sd`` = 0.3, ``time`` = ``lw.focal``).  ``p``, ``r``: the
    detection and R2 targets (scalars or one per gene; r NaN with flat shapes: only a is solved); ``source``:
    the positions of the copied lineage genes, if any; ``truth``: keep the truth curves."""
    return _gene_pool(_spec(shape, p, r, source), lw, np.asarray(time, dtype=float), float(sd), int(threads), truth)


def target_pool(mechanism: str, tf: Pool, p, r, lw: Law, shape: shapes.Shapes | None = None, source=None,
                threads: int = 2) -> Pool:
    """Calibrate the target sets of one mechanism against the TF sets of the same index (``tf``, a pool of
    :func:`gene_pool`) under a law, on its focal time.  ``shape``: the targets' own shapes (M_unrel only)."""
    own = shapes.Shapes.flat(len(tf)) if shape is None else shape
    return _target_pool(mechanism, tf, _spec(own, p, r, source), lw, int(threads))


def _gene_pool(spec: _Spec, lw: Law, time: np.ndarray, sd: float, threads: int, truth: bool) -> Pool:
    """Calibrate genes with their own shapes (ordering genes: sd 0; TF sets: sd 0.3) and evaluate them."""
    flat_pool = bool(np.all(spec.shape.kind == shapes.FLAT))
    cal = expect.calibrate_genes(spec.shape, spec.p, 0.0 if flat_pool else spec.r, lw.library, time, sd=sd,
                                 threads=threads)
    shape = shapes.Shapes(np.where(cal.flat, shapes.FLAT, spec.shape.kind),       # a flat gene keeps no shape
                          np.where(cal.flat, np.nan, spec.shape.centre), np.where(cal.flat, np.nan, spec.shape.scale))
    det, r2, m = _achieved(shapes.Genes(cal.a, cal.amp, shape).eta(time), lw.library, sd)
    return Pool("gene", cal.a, cal.amp, shape, spec.p, spec.r, spec.source, det, r2, cal.flat.copy(),
                cal.at_bound.copy(), "affine", True, m if truth else None)


def _target_pool(mechanism: str, tf: Pool, spec: _Spec, lw: Law, threads: int) -> Pool:
    """Calibrate the target sets of one (profile, mechanism) against the TF sets of the same index."""
    m = shapes.mechanism(mechanism)
    sd = float(shapes.fluctuation_sd(m.coef_y))
    cal = expect.calibrate_targets(m, tf.genes, spec.p, 0.0 if m.kind == "flat" else spec.r, lw.library, lw.focal,
                                   shape_y=spec.shape if m.kind == "unrelated" else None, threads=threads)
    flat, bound = (tf.flat.copy(), tf.at_bound.copy()) if m.kind == "ident" else (cal.flat.copy(), cal.at_bound.copy())
    _, eta_y = _focal_eta(mechanism, tf.genes, cal.a, cal.amp, spec.shape, lw.focal)
    det, r2, truth = _achieved(eta_y, lw.library, sd)
    return Pool("target", cal.a, cal.amp, spec.shape, spec.p, spec.r, spec.source, det, r2, flat, bound, m.link,
                True, truth)


def _reused_gene_pool(pool: Pool, lw: Law, time: np.ndarray, sd: float, truth: bool) -> Pool:
    det, r2, m = _achieved(pool.genes.eta(time), lw.library, sd)
    return Pool("gene", pool.a, pool.amp, pool.shape, pool.p, pool.r, pool.source, det, r2, pool.flat, pool.at_bound,
                pool.link, False, m if truth else None)


def _reused_target_pool(mechanism: str, tf: Pool, pool: Pool, lw: Law) -> Pool:
    _, eta_y = _focal_eta(mechanism, tf.genes, pool.a, pool.amp, pool.shape, lw.focal)
    det, r2, truth = _achieved(eta_y, lw.library, float(shapes.fluctuation_sd(shapes.mechanism(mechanism).coef_y)))
    return Pool("target", pool.a, pool.amp, pool.shape, pool.p, pool.r, pool.source, det, r2, pool.flat,
                pool.at_bound, pool.link, False, truth)


def _focal_cells(d: dsg.Design) -> list[tuple[str, str]]:
    """The (profile, mechanism) of the target pools of a design, in the order of their draws: each profile with
    the profiled mechanisms of the design, M_flat last."""
    mechanisms = [m for m in dsg.mechanisms(d) if m != dsg.FLAT]
    return [(p, m) for p in dsg.PROFILES for m in mechanisms] + [(FLAT_PROFILE, dsg.FLAT)]


def _draw_ordering(lin: inputs.Lineage, rng: np.random.Generator) -> _Spec:
    """The ordering genes before calibration: each copies (detect_frac, r2_t) of an E_extra gene drawn with
    replacement, then takes an ordering-type shape."""
    source = rng.integers(0, lin.n_extra, lin.n_O)
    return _spec(shapes.draw_ordering_shapes(rng, lin.n_O), lin.extra_detect[source], lin.extra_r2[source], source)


def _draw_focal(d: dsg.Design, lin: inputs.Lineage, rng: np.random.Generator, n_sets: int
                ) -> tuple[dict[str, _Spec], dict[tuple[str, str], _Spec]]:
    """The focal pools before calibration, in the order of the module docstring.  ``d.focal_detection`` is the
    detection of every focal gene of the core family, with r_TF and r_tgt the lineage's medians; None means that
    each set copies (detect_frac, r2_t) of a screened TF or of a screened E2 target drawn with replacement."""
    S, fixed = int(n_sets), d.focal_detection is not None
    none = shapes.Shapes.flat(S)
    tf: dict[str, _Spec] = {}
    for profile in dsg.PROFILES:
        shape = shapes.draw_tf_shapes(rng, S, profile)
        if fixed:
            tf[profile] = _spec(shape, d.focal_detection, lin.r_tf)
        else:
            source = rng.integers(0, lin.n_tf, S)
            tf[profile] = _spec(shape, lin.tf_detect[source], lin.tf_r2[source], source)
    target: dict[tuple[str, str], _Spec] = {}
    for profile, mechanism in _focal_cells(d)[:-1]:
        if mechanism == "M_ident":                      # copies the TF set of its index: nothing is drawn
            target[(profile, mechanism)] = _Spec(tf[profile].shape, tf[profile].p, tf[profile].r, tf[profile].source)
            continue
        source = None if fixed else rng.integers(0, lin.n_target, S)
        shape = shapes.draw_ordering_shapes(rng, S) if mechanism == "M_unrel" else none
        if fixed:
            target[(profile, mechanism)] = _spec(shape, d.focal_detection, lin.r_tgt)
        else:
            target[(profile, mechanism)] = _spec(shape, lin.target_detect[source], lin.target_r2[source], source)
    if fixed:
        tf[FLAT_PROFILE] = _spec(none, d.focal_detection, math.nan)
        target[(FLAT_PROFILE, dsg.FLAT)] = _spec(none, d.focal_detection, math.nan)
    else:
        a, b = rng.integers(0, lin.n_tf, S), rng.integers(0, lin.n_target, S)
        tf[FLAT_PROFILE] = _spec(none, lin.tf_detect[a], math.nan, a)
        target[(FLAT_PROFILE, dsg.FLAT)] = _spec(none, lin.target_detect[b], math.nan, b)
    return tf, target


def _calibrate_focal(tf_specs: Mapping[str, _Spec], target_specs: Mapping[tuple[str, str], _Spec], lw: Law,
                     threads: int) -> tuple[dict[str, Pool], dict[tuple[str, str], Pool]]:
    """TF sets first (a target is calibrated against the TF set of its index), then the target sets."""
    tf = {profile: _gene_pool(spec, lw, lw.focal, shapes.SIGMA_EPS, threads, True)
          for profile, spec in tf_specs.items()}
    target = {(profile, mechanism): _target_pool(mechanism, tf[profile], spec, lw, threads)
              for (profile, mechanism), spec in target_specs.items()}
    return tf, target


def _resolved_specs(d: dsg.Design, base: "Params") -> tuple[dict[str, _Spec], dict[tuple[str, str], _Spec]]:
    """The focal pools of ``base`` with their shapes, R2 targets and sources, at the focal detection of ``d``
    (ofat6: 'focal (a, b) re-solved' at detection 0.10)."""
    cells = _focal_cells(d)
    profiles = list(dict.fromkeys(p for p, _ in cells))
    tf = {p: _spec(base.tf_pool(p).shape if p else shapes.Shapes.flat(base.n_sets), d.focal_detection,
                   base.tf_pool(p).r, base.tf_pool(p).source) for p in profiles}
    target = {}
    for p, m in cells:
        pool = base.target_pool(p, m)
        shape = tf[p].shape if m == "M_ident" else pool.shape
        target[(p, m)] = _spec(shape, d.focal_detection, pool.r, pool.source)
    return tf, target


def build_params(name, inp, base: Params | None = None, n_sets: int = dsg.N_SETS, threads: int = 2) -> Params:
    """Draw and calibrate (or take over) the parameter sets of a design, and evaluate them under its law.

    ``inp``: the inputs (``inputs.load()``, ``inputs.synthetic()``) or the design's lineage.  A design that draws
    its own sets (``Design.params`` is its own name: core, mimic_B_plasma, mimic_mono_macro, mimic_AT2_AT1): kappa
    on ``.calib``; the ordering genes on ``.genes`` and the focal pools on ``.focal`` (order: module docstring),
    calibrated jointly under the design's law (``expect.calibrate_genes``, ``calibrate_targets``).  A design that
    reuses the sets of another design takes them unchanged from ``base`` (built here when not given) with its own
    kappa, and records what they achieve under its own law (no tolerance): the one-factor designs and core_n10000
    (the core's sets; ofat6 solves its focal (a, b) or (a, c) again at detection 0.10, under its law, with the
    shapes and R2 targets of the core's sets), the full-size mimic designs (the sets of the lineage's mimic
    design), and m10 (the core's ordering genes; no focal pool).  A reusing design holds the focal pools of its
    own mechanisms only.  ``n_sets``: sets per focal pool (50; smaller only in tests).  Nothing is raised for a
    gene outside the tolerance: :meth:`Params.report` counts them.
    """
    d = dsg.design(name)
    lin = _lineage(inp, d)
    seconds: dict[str, float] = {}
    t0 = time.perf_counter()
    kappa, v = design_kappa(d)
    lw = law(d, lin, kappa)
    seconds["kappa_and_law"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    if d.params == d.name:
        ordering = _gene_pool(_draw_ordering(lin, common.rng(dsg.design_stream(d, "genes"))), lw, lw.tau, 0.0, threads,
                              False)
        seconds["ordering"] = time.perf_counter() - t1
        t2 = time.perf_counter()
        tf, target = _calibrate_focal(*_draw_focal(d, lin, common.rng(dsg.design_stream(d, "focal")), n_sets), lw,
                                      threads)
        seconds["focal"] = time.perf_counter() - t2
    else:
        if base is None:
            base = build_params(d.params, inp, n_sets=n_sets, threads=threads)
        if base.design != d.params:
            raise ValueError(f"{d.name} uses the sets of {d.params}, not those of {base.design}")
        n_sets = base.n_sets
        ordering = _reused_gene_pool(base.ordering, lw, lw.tau, 0.0, False)
        seconds["ordering"] = time.perf_counter() - t1
        t2 = time.perf_counter()
        if d.kind == "m10":
            tf, target = {}, {}
        elif d.focal_detection != dsg.design(d.params).focal_detection:
            tf, target = _calibrate_focal(*_resolved_specs(d, base), lw, threads)
        else:
            cells = _focal_cells(d)
            tf = {p: _reused_gene_pool(base.tf_pool(p), lw, lw.focal, shapes.SIGMA_EPS, True)
                  for p in dict.fromkeys(p for p, _ in cells)}
            target = {(p, m): _reused_target_pool(m, tf[p], base.target_pool(p, m), lw) for p, m in cells}
        seconds["focal"] = time.perf_counter() - t2
    seconds["total"] = time.perf_counter() - t0
    return Params(d.name, d.params, lin.lineage, int(n_sets), float(kappa), float(v), ordering, tf, target, {}, {},
                  seconds)


def ordering_truth(params: Params, lw: Law) -> np.ndarray:
    """The truth curves m*(u*) of the ordering genes at the points of a law, (T, n_O) (not stored in the file)."""
    return expect.truth_curve(params.ordering.genes.eta(lw.tau), lw.library, 0.0)


# ----------------------------------------------------------------------------
# Parameter files
# ----------------------------------------------------------------------------

_ARRAYS = ("a", "amp", "p", "r", "source", "detection", "r2", "flat", "at_bound")


def params_path(root, name) -> Path:
    """``<root>/params/<design>.npz`` (the record of the achieved errors is the ``.json`` beside it)."""
    return Path(root) / PARAMS_DIR / f"{dsg.design(name).name}.npz"


def save(params: Params, root) -> Path:
    """Write the parameter sets to ``<root>/params/<design>.npz`` and :meth:`Params.report` to the ``.json``
    beside it; returns the path of the ``.npz``."""
    path = params_path(root, params.design)
    common.ensure_dir(path.parent)
    arrays: dict[str, np.ndarray] = {}
    pools = {}
    for name, pool in params.pools().items():
        for f in _ARRAYS:
            arrays[f"{name}.{f}"] = getattr(pool, f)
        arrays[f"{name}.kind"], arrays[f"{name}.centre"] = pool.shape.kind, pool.shape.centre
        arrays[f"{name}.scale"] = pool.shape.scale
        if pool.truth is not None:
            arrays[f"{name}.truth"] = pool.truth
        pools[name] = {"kind": pool.kind, "link": pool.link, "calibrated": bool(pool.calibrated)}
    for name, value in params.extra.items():
        arrays[f"extra.{name}"] = np.asarray(value)
    meta = {"design": params.design, "sets": params.sets, "lineage": params.lineage, "n_sets": int(params.n_sets),
            "kappa": float(params.kappa), "cramers_v": float(params.cramers_v), "pools": pools,
            "seconds": dict(params.seconds)}
    arrays["meta"] = np.array(json.dumps(meta))
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp, path)
    common.write_json(params.report(), path.with_suffix(".json"))
    return path


def load(root, name) -> Params:
    """The parameter sets of a design from ``<root>/params/<design>.npz``."""
    with np.load(params_path(root, name), allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays["meta"]))

    def pool(prefix: str) -> Pool:
        info = meta["pools"][prefix]
        shape = shapes.Shapes(arrays[f"{prefix}.kind"], arrays[f"{prefix}.centre"], arrays[f"{prefix}.scale"])
        return Pool(info["kind"], *(arrays[f"{prefix}.{f}"] for f in _ARRAYS[:2]), shape,
                    *(arrays[f"{prefix}.{f}"] for f in _ARRAYS[2:]), info["link"], bool(info["calibrated"]),
                    arrays.get(f"{prefix}.truth"))

    tf, target, more = {}, {}, {}
    for prefix in meta["pools"]:
        parts = prefix.split(".")
        if parts[0] == "tf":
            tf["" if parts[1] == "flat" else parts[1]] = pool(prefix)
        elif parts[0] == "target":
            target[("" if parts[1] == "flat" else parts[1], parts[2])] = pool(prefix)
        elif parts[0] == "more":
            more[parts[1]] = pool(prefix)
    extra = {k[len("extra."):]: v for k, v in arrays.items() if k.startswith("extra.")}
    return Params(meta["design"], meta["sets"], meta["lineage"], int(meta["n_sets"]), float(meta["kappa"]),
                  float(meta["cramers_v"]), pool("ordering"), tf, target, more, extra, dict(meta["seconds"]))


# ----------------------------------------------------------------------------
# Counts
# ----------------------------------------------------------------------------


def block_genes(n_cells: int) -> int:
    """Genes per block of count draws: about ``BLOCK_ELEMENTS`` cell-gene values (at least one gene)."""
    return max(1, BLOCK_ELEMENTS // max(int(n_cells), 1))


def eta_blocks(genes: shapes.Genes, t, donor=None, gamma=None, fluct=None, block: int | None = None
               ) -> Iterator[np.ndarray]:
    """Blocks of the log-rates of consecutive genes, each (genes in the block, cells), for :func:`nb_counts`:
    a_g + b_g phi_g(t_i), plus ``gamma[g, donor_i]`` (donor effects, (G, D)) and ``fluct[g, i]`` (a cell
    fluctuation or coupling term, (G, n)) where given.  ``t``: the genes' time in each cell, (n,)."""
    t = np.asarray(t, dtype=float)
    step = block_genes(t.size) if block is None else int(block)
    donor = None if donor is None else np.asarray(donor, dtype=np.int64)
    for lo in range(0, len(genes), step):
        hi = min(lo + step, len(genes))
        eta = np.ascontiguousarray(genes[lo:hi].eta(t).T)
        if gamma is not None:
            eta += np.asarray(gamma)[lo:hi][:, donor]
        if fluct is not None:
            eta += np.asarray(fluct)[lo:hi]
        yield eta


def nb_counts(rng: np.random.Generator, blocks: Iterable[np.ndarray], lib, zero_prob: float = 0.0) -> sp.csr_matrix:
    """Counts Y_ig ~ NB(mean lib_i exp(eta_gi), size 5) as a sparse int32 matrix (cells x genes, CSR).

    ``blocks``: arrays (genes in the block, cells) of the log-rates eta (donor effects, fluctuation and coupling
    included), consecutive genes in column order; ``lib``: (cells,).  The counts are drawn gene after gene, each
    gene over the cells in order, so the draws do not depend on how the genes are cut into blocks; only the
    nonzero counts of a block are kept.  ``zero_prob`` > 0 (ofat7): after all counts, one uniform per gene and
    cell in the same order, and a count becomes an extra zero where its uniform is below ``zero_prob`` (one
    independent indicator per gene and cell).
    """
    lib = np.asarray(lib, dtype=float)
    n = lib.size
    data, cols, per_gene, places = [], [], [], []
    for eta in blocks:
        eta = np.asarray(eta, dtype=float)
        if eta.ndim != 2 or eta.shape[1] != n:
            raise ValueError(f"a block of log-rates must have shape (genes, {n}), not {eta.shape}")
        mean = np.exp(eta)
        mean *= lib
        mean += SIZE
        np.divide(SIZE, mean, out=mean)                 # success probability size / (size + mean)
        y = rng.negative_binomial(SIZE, mean)
        nz = np.flatnonzero(y)
        data.append(y.ravel()[nz].astype(np.int32))
        cols.append((nz % n).astype(np.int32))
        per_gene.append(np.count_nonzero(y, axis=1))
        if zero_prob > 0.0:
            places.append(nz)
    if zero_prob > 0.0:                                 # the indicators follow the counts of every gene
        for k, nz in enumerate(places):
            keep = rng.random((per_gene[k].size, n)).ravel()[nz] >= zero_prob
            gene = np.repeat(np.arange(per_gene[k].size), per_gene[k])
            per_gene[k] = np.bincount(gene[keep], minlength=per_gene[k].size)
            data[k], cols[k] = data[k][keep], cols[k][keep]
    values = np.concatenate(data) if data else np.zeros(0, dtype=np.int32)
    index = np.concatenate(cols) if cols else np.zeros(0, dtype=np.int32)
    count = np.concatenate(per_gene) if per_gene else np.zeros(0, dtype=np.int64)
    by_gene = sp.csr_matrix((values, index, np.concatenate([[0], np.cumsum(count)])), shape=(count.size, n))
    out = by_gene.T.tocsr()
    out.sort_indices()
    return out


def focal_log_rates(params: Params, pairs: Sequence[dsg.Pair], t, eps, eps2=None) -> np.ndarray:
    """Log-rates of the focal genes of a dataset before donor effects, (2 P, cells), row 2 i the TF of pair i and
    row 2 i + 1 its target: the noise-free log-rates of ``Params.focal_eta`` at the cells' focal time ``t`` plus
    the mechanism's fluctuation coef[0] eps_i + coef[1] eps'_i.  ``eps``: (P, cells), one row per pair; ``eps2``:
    one row per pair whose mechanism has a coefficient on eps' (M_ident), in pair order."""
    t = np.asarray(t, dtype=float)
    out = np.empty((2 * len(pairs), t.size))
    second = {i: k for k, i in enumerate(second_pairs(pairs))}
    groups: dict[tuple[str, str], list[int]] = {}
    for i, p in enumerate(pairs):
        groups.setdefault((p.profile, p.mechanism), []).append(i)
    for (profile, mechanism), members in groups.items():
        idx = np.array(members)
        m = shapes.mechanism(mechanism)
        eta_x, eta_y = params.focal_eta(mechanism, profile, t, [pairs[i].tf_set for i in members],
                                        [pairs[i].target_set for i in members])
        fx, fy = m.coef_x[0] * eps[idx], m.coef_y[0] * eps[idx]
        if members[0] in second:
            e2 = np.asarray(eps2)[[second[i] for i in members]]
            fx, fy = fx + m.coef_x[1] * e2, fy + m.coef_y[1] * e2
        out[2 * idx], out[2 * idx + 1] = eta_x.T + fx, eta_y.T + fy
    return out


def second_pairs(pairs: Sequence[dsg.Pair]) -> list[int]:
    """Positions of the pairs whose mechanism uses the second fluctuation eps' (M_ident)."""
    def uses(p: dsg.Pair) -> bool:
        m = shapes.mechanism(p.mechanism)
        return m.coef_x[1] != 0.0 or m.coef_y[1] != 0.0
    return [i for i, p in enumerate(pairs) if uses(p)]


# ----------------------------------------------------------------------------
# A dataset
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Dataset:
    """One simulated dataset.

    ``Y``: counts, cells x genes, CSR int32; gene columns: the ordering genes, then the focal genes in pair order
    (TF, target).  ``roles``: (genes,) int8 codes ``ROLE_ORDERING``, ``ROLE_TF``, ``ROLE_TARGET``.  Cells, (n,)
    each: ``tau``, ``u_star``, ``donor`` (codes 0..``donors`` - 1), ``lib`` (lib_nondom), ``lib_all`` (the
    all-gene library of ofat9, else None), the pseudo-state masks ``root`` and ``terminal``, ``source`` (mimic:
    the copied real cell).  ``pairs``: the pair layout of the replicate (``design.pairs``); ``tf``, ``target``:
    (P,) gene columns of each pair; ``tf_set``, ``target_set``: (P,) indices of its parameter sets.  ``gamma``:
    the donor effects, (genes, donors).  ``focal_mean``: (n, 2 P), the mean count of each focal gene in each cell
    given the cell's latent draws (time, library, donor effect, eps), before extra zeros, columns in the order of
    the focal block; ``zero_prob``: the probability of an extra zero.
    """
    design: str
    r: int | None
    label: str
    Y: sp.csr_matrix
    roles: np.ndarray
    tau: np.ndarray
    u_star: np.ndarray
    donor: np.ndarray
    donors: int
    lib: np.ndarray
    lib_all: np.ndarray | None
    root: np.ndarray
    terminal: np.ndarray
    source: np.ndarray | None
    pairs: tuple[dsg.Pair, ...]
    tf: np.ndarray
    target: np.ndarray
    tf_set: np.ndarray
    target_set: np.ndarray
    gamma: np.ndarray
    focal_mean: np.ndarray | None
    zero_prob: float

    @property
    def n(self) -> int:
        return self.Y.shape[0]

    @property
    def n_genes(self) -> int:
        return self.Y.shape[1]

    @property
    def n_ordering(self) -> int:
        return int((self.roles == ROLE_ORDERING).sum())

    @property
    def ordering(self) -> np.ndarray:
        """Columns of the ordering genes."""
        return np.flatnonzero(self.roles == ROLE_ORDERING)

    @property
    def focal(self) -> np.ndarray:
        """Columns of the focal genes, in the order of the focal block (TF, target of each pair)."""
        return np.flatnonzero(self.roles != ROLE_ORDERING)

    def library(self, which: str = dsg.LIBRARIES[0]) -> np.ndarray:
        """The library of an analysis: 'lib_nondom' (``lib``) or 'lib_all' (ofat9)."""
        if which == dsg.LIBRARIES[0]:
            return self.lib
        if which == dsg.LIBRARIES[1] and self.lib_all is not None:
            return self.lib_all
        raise KeyError(f"{self.design} has no library {which!r}")


def generate(name, params: Params, cells: Cells, pairs: Sequence[dsg.Pair], rng: np.random.Generator, *,
             donor_sd: float = shapes.SIGMA_DONOR, label: str = "", r: int | None = None,
             keep_mean: bool = True) -> Dataset:
    """The genes and counts of a dataset on given cells (``sim.leadlag_dgp``, ``sim.leadlag_mechanisms``).

    Draws, in this order: the donor effects gamma_dg ~ N(0, ``donor_sd``^2), (genes, donors) with the genes in
    column order (those of the two genes of an M_flat pair are drawn and set to 0; an M_ident target has its own);
    eps ~ N(0, 0.3^2), (pairs, cells); eps' ~ N(0, 0.3^2) for the M_ident pairs, (those pairs, cells); the counts
    (:func:`nb_counts`: the ordering genes on tau, then the focal genes on tau or, in a mimic design, on u*).
    ``pairs``: the pair layout (``design.pairs(name, r)``); a pair needs the TF and target sets of its indices in
    ``params``.  ``donor_sd`` = 0 gives the reference-donor law (tests).
    """
    d = dsg.design(name)
    pairs = tuple(pairs)
    n, n_o, P = cells.n, len(params.ordering), len(pairs)
    G = n_o + 2 * P
    gamma = donor_sd * rng.standard_normal((G, cells.donors))
    for i, p in enumerate(pairs):
        if not shapes.mechanism(p.mechanism).donor_effects:
            gamma[n_o + 2 * i: n_o + 2 * i + 2] = 0.0
    eps = shapes.SIGMA_EPS * rng.standard_normal((P, n))
    eps2 = shapes.SIGMA_EPS * rng.standard_normal((len(second_pairs(pairs)), n))
    focal_time = cells.u_star if d.focal_time == "u_star" else cells.tau
    focal = focal_log_rates(params, pairs, focal_time, eps, eps2) + gamma[n_o:][:, cells.donor] if P else None
    step = block_genes(n)
    focal_blocks = (focal[lo: lo + step] for lo in range(0, 2 * P, step)) if P else iter(())
    Y = nb_counts(rng, chain(eta_blocks(params.ordering.genes, cells.tau, cells.donor, gamma[:n_o]), focal_blocks),
                  cells.lib, zero_prob=d.zero_inflation)
    roles = np.full(G, ROLE_ORDERING, dtype=np.int8)
    tf = n_o + np.array([p.tf_gene for p in pairs], dtype=np.int64)
    target = n_o + np.array([p.target_gene for p in pairs], dtype=np.int64)
    roles[tf], roles[target] = ROLE_TF, ROLE_TARGET
    focal_mean = None
    if P and keep_mean:
        focal_mean = np.exp(focal.T)
        focal_mean *= cells.lib[:, None]
    return Dataset(d.name, r, label, Y, roles, cells.tau, cells.u_star, cells.donor, cells.donors, cells.lib,
                   cells.lib_all, cells.root, cells.terminal, cells.source, pairs, tf, target,
                   np.array([p.tf_set for p in pairs], dtype=np.int64),
                   np.array([p.target_set for p in pairs], dtype=np.int64), gamma, focal_mean,
                   float(d.zero_inflation))


def dataset(name, r: int, params: Params, inp, *, pairs: Sequence[dsg.Pair] | None = None,
            label: str | None = None, keep_mean: bool = True) -> Dataset:
    """The dataset of replicate ``r`` of a design, generated from its labels (nothing is written).

    The generator of ``sim.leadlag.<design>.rep<rrr>`` gives the cells (:func:`draw_cells`) and then the genes
    and counts (:func:`generate`); in a mimic design the cells come from ``<dataset>.cells``
    (:func:`draw_mimic_cells`).  ``params``: the parameter sets of the design (:func:`build_params`, :func:`load`);
    ``inp``: the inputs or the design's lineage.  ``pairs`` replaces the layout ``design.pairs(name, r)`` and
    ``label`` the dataset label (a timing-only dataset).
    """
    d = dsg.design(name)
    if d.kind == "m10":
        raise ValueError("the datasets of the design m10 are built by its own module")
    if params.design != d.name:
        raise ValueError(f"the parameter sets are those of {params.design}, not of {d.name}")
    lin = _lineage(inp, d)
    label = dsg.dataset_label(d, r) if label is None else label
    rng = common.rng(label)
    if d.density == "lineage":
        cells = draw_mimic_cells(d, lin, common.rng(dsg.Streams(label).cells()))
    else:
        cells = draw_cells(d, lin, params.kappa, rng)
    return generate(d, params, cells, dsg.pairs(d, r) if pairs is None else pairs, rng, label=label, r=r,
                    keep_mean=keep_mean)
