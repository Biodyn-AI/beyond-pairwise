"""M10, the global lead-lag test of component C2: contributions D, the statistic T, its permutations and intervals.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``): ``leadlag.m10`` (contributions, T, the gene-level
permutation, the two-sided p, the pigeonhole interval, Holm over the two primary lineages, the pooled T, Theta_TF
and Theta_decoy), ``leadlag.confirmatory`` (the family; the pooled T is reported with its interval and not tested),
``leadlag.direction_controls`` (Theta_decoy and the theta_P of the decoy pairs; the sign flip of T under time
reversal is a unit test), ``leadlag.control_pools`` and ``leadlag.naive_methods`` (M10u, the unmatched comparator),
``sim.leadlag_m10`` (M10, M10_TF, M10_pair, M10u, sequential stopping, the pigeonhole and the target-only bootstrap
interval, the power at level alpha / 2), ``sim.leadlag_truth`` (the DiD truth: T from truth curves with the
dataset's pairs, matched sets, decoys and orientations), ``sim.leadlag_methods`` (every statistic at each window
from one set of curves, the matched sets and decoys fixed), ``shared.resampling_rules`` ((i) fixed B or
Besag-Clifford stopping, percentile intervals; (ii) exact enumeration; (iii) the simulation),
``shared.p_value_empirical``, ``shared.pair_orientation``, ``shared.control_permutation_unit`` and ``shared.alpha``.

Everything here is a pure function of arrays.  Nothing reads a file or builds a stream label: every function that
draws takes a ``numpy.random.Generator`` from its caller, one per kind of draw (the permutations of each method,
the sets of M10u, the pigeonhole bootstrap, the target-only bootstrap).

Definitions
-----------
A pair j = (a_j, g_j) is a TF and a target.  The matched set M_g of a target is g and its m_g controls; a TF a has
r_a decoys d_a,1..d_a,r_a (``sagmb.leadlag.matching``).  For X a TF or a decoy and k a member of a matched set,
theta_P(X, k) = s A, with A the unoriented asymmetry of the pair (X, k) and s the sign of rho_P(0) of that same
pair on the full-data curves (+1 at 0), applied once (``sagmb.leadlag.theta``).

* **Contribution.**  D(a, k) = theta_P(a, k) - (1/r_a) sum_rho theta_P(d_a,rho, k).
* **Pair term.**  term_j = D(a_j, g_j) - (1/m_g) sum over the controls k of g_j of D(a_j, k).  More generally
  term_j(c) is the same expression with member c of M_g in the place of the target and the other members as its
  controls; c = 0 is the target itself.
* **Statistic.**  T = (1/J) sum_j term_j over the J pairs with m_g >= 1 and r_a >= 1 (edge-weighted).  ``T_tfw``,
  the TF-weighted mean (secondary), averages the pair terms within each TF and then over the TFs.  ``Theta_TF`` is
  T with theta_P(a, k) in the place of D (no decoy term), ``Theta_decoy`` is T with the decoy mean
  (1/r_a) sum_rho theta_P(d_a,rho, k) in the place of D, over the same J pairs, so that T = Theta_TF - Theta_decoy.
* **Permutation.**  A draw picks, independently for every unit, one member of the unit's matched set uniformly;
  the member replaces the target and the others are its controls.  The unit is the target gene (``unit='gene'``:
  the member replaces the gene in all of its pairs; M10 and M10_TF) or the pair (``unit='pair'``: an independent
  member per pair; M10_pair).  With W[u, c] the sum of w_j term_j(c) over the pairs of unit u (w_j the pair
  weights of the statistic), the statistic of a draw is sum_u W[u, pi(u)]; its mean over the draws is exactly 0.
* **p-value**, two-sided: a draw exceeds when |T*| >= |T|.  With a fixed number B of draws,
  p = (1 + b) / (B + 1).  With Besag-Clifford stopping the test stops at the h-th exceedance, on draw L, with
  p = h / L, and otherwise p = (1 + b) / (B_max + 1).  When the number of distinct draws is at most B (B_max),
  every assignment is enumerated once and p = b / N, the observed assignment being one of the N.  A test rejects
  at a level when p <= level.
* **M10u.**  S = the mean over the J pairs of theta_P(a_j, g_j).  A set replaces every target, in all of its
  pairs, by a pool gene drawn uniformly, without matching, each new pair with its own orientation; the two-sided
  p-value is (1 + #{|S*_b - mean S*| >= |S - mean S*|}) / (n_sets + 1).
* **Intervals.**  Pigeonhole bootstrap: TFs and target genes are resampled with replacement, independently; a
  pair weighs the product of the multiplicities of its TF and of its target; the pair terms are fixed;
  T_b = sum_j w_j term_j / sum_j w_j; the interval is the 2.5% and 97.5% percentiles (linear interpolation).  The
  target-only bootstrap resamples the target genes only.  A draw whose weights sum to 0 is drawn again.
* **Family.**  Holm over the lineage p-values; the pooled T = sum_L J_L T_L / sum_L J_L with a pigeonhole interval
  that resamples the genes once per draw for all lineages.

Windows
-------
:func:`contributions` computes every theta_P that the statistic needs at the candidate windows in one pass over
the curves and returns one :class:`Contributions` per window; the matched sets and the decoys are those of the
``Matching`` at every window.  Every test and interval takes the mapping of windows (or one window) and uses the
same draws at every window.

Order of the draws (one generator per call)
-------------------------------------------
* :func:`permutation_test`: one call ``rng.integers(0, sizes, size=(B, U))``, row b the draw b.  ``unit='gene'``:
  a column per target of the ``Matching`` in its order, ``sizes`` = 1 + m_g.  ``unit='pair'``: a column per pair
  with m_g >= 1 and r_a >= 1 in the caller's pair order, ``sizes`` = 1 + m_g of its target.  The value is the
  position of the chosen member in the matched set (0 the target, then the controls in the order of the
  ``Matching``).  The call is made once for all windows and statistics, whether or not a test stops, and not at
  all when every window is enumerated.
* :func:`m10u`: one call ``rng.integers(0, n_pool, size=(n_sets, G))``, a column per target of the ``Matching``.
* :func:`pigeonhole_interval`: per round, ``rng.integers(0, A', size=(n, A'))`` for the TFs and then
  ``rng.integers(0, G', size=(n, G'))`` for the targets, A' and G' the TFs and targets of the pairs in the
  statistic in increasing position, a row per resample; the multiplicity of a unit is the number of times its
  position is drawn.  The first round draws n = B resamples; a later round draws again the resamples of the round
  before whose weights sum to 0.  :func:`target_bootstrap_interval` makes the target call only.  Windows with the
  same pairs share the draws; a window with other pairs (a pair undefined at one window) continues the generator.

Undefined values
----------------
A theta_P is NaN when a correlation over the lag set of the window is undefined (``sagmb.leadlag.theta``).  A pair
of which any value, over the TF, its decoys and the members of the matched set, is undefined at a window leaves
the statistic at that window and is counted (``n_pairs_undefined``); the rule is the same for every member of the
set, so the permutation stays exact.  Pairs with m_g = 0 or r_a = 0 leave the statistic at every window and are
counted (``n_pairs_no_control``, ``n_pairs_no_decoy``).  With no pair left the statistic and the p-value are NaN.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..common import PRESPECIFIED
from . import theta as th
from .matching import Matching

ALPHA = float(PRESPECIFIED["shared"]["alpha"])
LAMBDAS = th.LAMBDAS
H_STOP = 20                    # Besag-Clifford stopping: the number of exceedances (shared.resampling_rules)
B_PERMUTATION = 10_000         # leadlag.m10: draws of the application's permutation (fixed B)
B_BOOTSTRAP = 2_000            # leadlag.m10: resamples of the application's pigeonhole interval
N_SETS = 200                   # sets of M10u
LEVEL = 0.95                   # level of the percentile intervals
TIE_TOL = 1e-12                # a null statistic this close below the observed one, relative to the sum of the
#                                largest absolute entries of the units, counts as equal to it (rounding)
STATISTICS = ("T", "T_tfw", "Theta_TF", "Theta_decoy")
EDGE_STATISTICS = ("T", "Theta_TF", "Theta_decoy")
_SOURCE = {"T": "d", "T_tfw": "d", "Theta_TF": "theta", "Theta_decoy": "decoy"}
_BLOCK = 1 << 22               # elements of one block of draws x units (or resamples x pairs)


# ----------------------------------------------------------------------------
# p-values and decisions
# ----------------------------------------------------------------------------


def sequential_p(exceed, h: int | None = None) -> tuple[float, int, int, bool]:
    """The p-value of a Monte Carlo test from the exceedance indicators of its draws, in the order drawn.

    ``h`` None: the fixed-B form, p = (1 + b) / (B + 1) with B = ``len(exceed)`` (``shared.p_value_empirical``).
    ``h`` an integer: Besag-Clifford stopping (``shared.resampling_rules``): the test stops at the ``h``-th
    exceedance; when that falls on draw L, p = h / L; with fewer than ``h`` exceedances among the B_max =
    ``len(exceed)`` draws, p = (1 + b) / (B_max + 1).  Returns ``(p, draws read, exceedances among them,
    stopped)``; indicators after the stopping draw are not read.
    """
    exceed = np.asarray(exceed, dtype=bool)
    if exceed.ndim != 1 or exceed.size == 0:
        raise ValueError("the exceedance indicators must be a non-empty one-dimensional array")
    if h is not None:
        if int(h) < 1:
            raise ValueError("the number of exceedances that stops the test must be at least 1")
        hits = np.flatnonzero(exceed)
        if hits.size >= h:
            used = int(hits[int(h) - 1]) + 1
            return int(h) / used, used, int(h), True
    b = int(np.count_nonzero(exceed))
    return (1 + b) / (exceed.size + 1), int(exceed.size), b, False


def decide(p, level: float = ALPHA) -> np.ndarray:
    """A test rejects at ``level`` when p <= level; False for a p-value that is NaN.  Array in, array out."""
    with np.errstate(invalid="ignore"):
        return np.asarray(p, dtype=float) <= float(level)


def holm(p, level: float = ALPHA) -> tuple[np.ndarray, np.ndarray]:
    """Holm's step-down procedure over a family of p-values (``leadlag.m10``: the two primary lineages).

    With p_(1) <= ... <= p_(n), the adjusted p-value of p_(i) is max over k <= i of min(1, (n - k + 1) p_(k)).
    Returns ``(reject, adjusted)`` in the order given, ``reject`` = ``adjusted <= level``: the hypothesis of
    p_(i) is called while (n - i + 1) p_(i) <= level, and none after the first that fails.
    """
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or np.any(np.isnan(p)) or np.any(p < 0) or np.any(p > 1):
        raise ValueError("Holm needs a one-dimensional array of p-values in [0, 1]")
    n = p.size
    order = np.argsort(p, kind="stable")
    stepped = np.maximum.accumulate(np.minimum(1.0, (n - np.arange(n)) * p[order]))
    adjusted = np.empty(n)
    adjusted[order] = stepped
    return adjusted <= float(level), adjusted


def pooled_statistic(values, n_pairs) -> float:
    """The pooled T = sum_L J_L T_L / sum_L J_L over lineages (``leadlag.m10``); NaN when no lineage has a pair.

    ``values`` and ``n_pairs``: the statistic and the J of every lineage.  A lineage with J = 0 has no weight.
    """
    t = np.asarray(values, dtype=float)
    j = np.asarray(n_pairs, dtype=float)
    if t.shape != j.shape or t.ndim != 1 or np.any(j < 0):
        raise ValueError("values and n_pairs must be two one-dimensional arrays of one length, n_pairs >= 0")
    if not j.sum() > 0:
        return float("nan")
    return float(np.sum(np.where(j > 0, j * t, 0.0)) / j.sum())


# ----------------------------------------------------------------------------
# Layout: which theta_P the statistic needs
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Layout:
    """The pairs of the statistic and the combinations (X, k) of which it needs theta_P.

    J0 pairs have m_g >= 1 and r_a >= 1, in the caller's pair order.  ``combo[j, x, c]`` is the row, in ``ix`` and
    ``iy``, of the combination (X, k) with X the TF of pair j (x = 0) or its decoy x (x = 1..r_a) and k member c
    of the matched set of its target (c = 0 the target, c = 1..m_g its controls, in the order of the
    ``Matching``); -1 where the pair has no such decoy or member.  A combination that several pairs need is
    listed once.

    ``ix``, ``iy`` (C,): the column, in the caller's curves, of X and of k.  ``pair`` (J0,): position of the pair
    in the caller's pair list.  ``pair_tf``, ``pair_target`` (J0,): position of its TF in ``Matching.tfs`` and of
    its target in ``Matching.targets``.  ``n_members`` (J0,): 1 + m_g.  ``n_decoys`` (J0,): r_a.
    ``target_sizes`` (G,): 1 + m_g of every target of the ``Matching``.  ``n_tfs``: the TFs of the ``Matching``.
    ``counts``: ``n_pairs``, ``n_pairs_no_control``, ``n_pairs_no_decoy``, ``n_pairs_no_control_no_decoy`` and
    ``n_pairs_matched`` (= J0).
    """

    ix: np.ndarray
    iy: np.ndarray
    combo: np.ndarray
    pair: np.ndarray
    pair_tf: np.ndarray
    pair_target: np.ndarray
    n_members: np.ndarray
    n_decoys: np.ndarray
    target_sizes: np.ndarray
    n_tfs: int
    counts: dict

    @property
    def n_pairs(self) -> int:
        """J0: the pairs with at least one control and one decoy."""
        return int(self.pair.size)

    @property
    def tf_col(self) -> np.ndarray:
        """(J0,) curve column of the TF of each pair."""
        return self.ix[self.combo[:, 0, 0]]

    @property
    def target_col(self) -> np.ndarray:
        """(J0,) curve column of the target of each pair."""
        return self.iy[self.combo[:, 0, 0]]


def _side(side, name: str) -> tuple[np.ndarray, np.ndarray]:
    sets = np.asarray(side.sets(), dtype=np.int64)
    n = np.asarray(side.n, dtype=np.int64)
    if np.any(sets[:, 0] < 0) or not np.array_equal((sets[:, 1:] >= 0).sum(axis=1), n):
        raise ValueError(f"the matched genes of the {name} do not agree with their counts")
    return sets, n


def layout(matching: Matching, gene_col=None) -> Layout:
    """The pairs and combinations of M10 for one matching (``leadlag.m10``: the J pairs with m_g >= 1, r_a >= 1).

    ``matching``: the result of ``sagmb.leadlag.matching.match`` for the analysed pair set.  ``gene_col``: for
    every row of the matching table, the column of that gene in the curves that will be used (default: the row
    number itself).  The layout does not depend on the window.
    """
    target_sets, m_all = _side(matching.targets, "targets")
    tf_sets, r_all = _side(matching.tfs, "TFs")
    ia = np.asarray(matching.pair_tf_index, dtype=np.int64)
    ig = np.asarray(matching.pair_target_index, dtype=np.int64)
    if ia.shape != ig.shape or ia.ndim != 1:
        raise ValueError("the matching must give one TF position and one target position per pair")
    no_control, no_decoy = m_all[ig] == 0, r_all[ia] == 0
    pair = np.flatnonzero(~no_control & ~no_decoy)
    x = tf_sets[ia[pair]]                                    # (J0, 1 + r): the TF, then its decoys
    y = target_sets[ig[pair]]                                # (J0, 1 + m): the target, then its controls
    valid = (x >= 0)[:, :, None] & (y >= 0)[:, None, :]
    n_rows = 1 + int(max(tf_sets.max(initial=0), target_sets.max(initial=0)))
    code = x[:, :, None] * n_rows + y[:, None, :]
    distinct, inverse = np.unique(code[valid], return_inverse=True)
    combo = np.full(valid.shape, -1, dtype=np.int64)
    combo[valid] = inverse
    x_row, y_row = distinct // n_rows, distinct % n_rows
    if gene_col is None:
        ix, iy = x_row, y_row
    else:
        col = np.asarray(gene_col)
        if col.ndim != 1 or col.dtype.kind not in "iu" or col.size < n_rows:
            raise ValueError("gene_col must be a 1-d integer array with one entry per row of the matching table")
        ix, iy = col[x_row].astype(np.int64), col[y_row].astype(np.int64)
        if np.any(ix < 0) or np.any(iy < 0):
            raise ValueError("a gene of the statistic has no curve column")
    counts = {"n_pairs": int(ia.size), "n_pairs_no_control": int(no_control.sum()),
              "n_pairs_no_decoy": int(no_decoy.sum()),
              "n_pairs_no_control_no_decoy": int((no_control & no_decoy).sum()), "n_pairs_matched": int(pair.size)}
    return Layout(ix=ix, iy=iy, combo=combo, pair=pair, pair_tf=ia[pair], pair_target=ig[pair],
                  n_members=1 + m_all[ig[pair]], n_decoys=r_all[ia[pair]], target_sizes=1 + m_all,
                  n_tfs=int(r_all.size), counts=counts)


# ----------------------------------------------------------------------------
# Contributions and statistics at one window
# ----------------------------------------------------------------------------


def _terms(values: np.ndarray, n_members: np.ndarray) -> np.ndarray:
    """Pair terms under every replacement: ``out[j, c]`` = v[j, c] - (sum of the other members of j) / m_g.

    ``values`` (J0, 1 + m), read where c < ``n_members[j]``; NaN in the output beyond.
    """
    member = np.arange(values.shape[1])[None, :] < n_members[:, None]
    total = np.where(member, values, 0.0).sum(axis=1, keepdims=True)
    return np.where(member, values - (total - values) / (n_members[:, None] - 1), np.nan)


@dataclass(frozen=True, eq=False)
class Contributions:
    """The contributions of M10 at one window, for the J0 pairs of a :class:`Layout`.

    ``a``, ``s`` (C,): the unoriented asymmetry and the orientation of every combination of the layout.
    ``values`` (J0, 1 + r, 1 + m): theta_P = s a of (TF or decoy, member), NaN where the pair has no such decoy or
    member or the value is undefined; ``values[:, 1:, 0]`` are the theta_P of the decoy pairs (decoy, target).
    ``theta`` (J0, 1 + m): theta_P(a_j, member c).  ``decoy`` (J0, 1 + m): the mean over the decoys of a_j of
    theta_P(decoy, member c).  ``kept`` (J0,) bool: the pairs in the statistic at this window.
    ``n_undefined``: the pairs of the layout left out because a value is undefined.
    """

    lam: float
    layout: Layout
    a: np.ndarray
    s: np.ndarray
    values: np.ndarray
    theta: np.ndarray
    decoy: np.ndarray
    kept: np.ndarray
    n_undefined: int

    @property
    def d(self) -> np.ndarray:
        """(J0, 1 + m): D(a_j, member c) = theta_P(a_j, c) - the decoy mean."""
        return self.theta - self.decoy

    @property
    def J(self) -> int:
        """The number of pairs in the statistic."""
        return int(self.kept.sum())

    def source(self, statistic: str) -> np.ndarray:
        """(J0, 1 + m): the per-member values that ``statistic`` contrasts (D, theta_P or the decoy mean)."""
        if statistic not in _SOURCE:
            raise ValueError(f"{statistic!r} is not one of {STATISTICS}")
        return getattr(self, _SOURCE[statistic])

    def terms(self, statistic: str = "T") -> np.ndarray:
        """(J0, 1 + m): term_j(c), the pair term with member c in the place of the target; column 0 is the
        observed pair term.  NaN beyond the matched set and for a pair with an undefined value."""
        return _terms(self.source(statistic), self.layout.n_members)

    def pair_terms(self, statistic: str = "T") -> np.ndarray:
        """(J0,): the observed pair terms (NaN for a pair with an undefined value)."""
        return self.terms(statistic)[:, 0]

    def weights(self, statistic: str = "T") -> np.ndarray:
        """(J0,): the pair weights of the statistic, summing to 1 over the kept pairs and 0 elsewhere.

        Edge-weighted statistics: 1 / J.  ``T_tfw``: 1 / (A' n_a), n_a the kept pairs of the pair's TF and A' the
        TFs with a kept pair.
        """
        if statistic not in _SOURCE:
            raise ValueError(f"{statistic!r} is not one of {STATISTICS}")
        w = np.zeros(self.kept.size)
        if not self.kept.any():
            return w
        if statistic == "T_tfw":
            per_tf = np.bincount(self.layout.pair_tf[self.kept], minlength=self.layout.n_tfs)
            w[self.kept] = 1.0 / (per_tf[self.layout.pair_tf[self.kept]] * np.count_nonzero(per_tf))
        else:
            w[self.kept] = 1.0 / self.J
        return w

    def statistic(self, statistic: str = "T") -> float:
        """The value of ``statistic`` ('T', 'T_tfw', 'Theta_TF' or 'Theta_decoy'); NaN without a pair."""
        if not self.kept.any():
            self.source(statistic)
            return float("nan")
        return float(np.sum(self.weights(statistic)[self.kept] * self.pair_terms(statistic)[self.kept]))

    @property
    def T(self) -> float:
        return self.statistic("T")

    @property
    def T_tfw(self) -> float:
        return self.statistic("T_tfw")

    @property
    def Theta_TF(self) -> float:
        return self.statistic("Theta_TF")

    @property
    def Theta_decoy(self) -> float:
        return self.statistic("Theta_decoy")

    def summary(self) -> dict:
        """The four statistics and the counts: the counts of the layout, ``n_pairs_undefined``, ``J`` and the
        distinct TFs and targets of the J pairs (``n_tfs``, ``n_targets``)."""
        lay = self.layout
        out = {name: self.statistic(name) for name in STATISTICS}
        out.update(lay.counts)
        out.update(n_pairs_undefined=int(self.n_undefined), J=self.J,
                   n_tfs=int(np.unique(lay.pair_tf[self.kept]).size),
                   n_targets=int(np.unique(lay.pair_target[self.kept]).size))
        return out


def from_asymmetry(lay: Layout, a, s, lam: float, pairs=None) -> Contributions:
    """The contributions at one window from the unoriented asymmetries and the orientations of the combinations.

    ``a``, ``s`` (C,): for every combination of ``lay`` (``lay.ix``, ``lay.iy``), the unoriented asymmetry A of
    rho_P and the orientation (+1, -1; NaN where undefined).  theta_P = s A, the orientation applied once
    (``leadlag.m10``).  ``pairs``: None, and the statistic keeps the pairs of which every value is defined; or a
    boolean array (J0,) of the pairs to keep, for a statistic over a set of pairs fixed elsewhere (the DiD truth
    of ``sim.leadlag_truth`` keeps the dataset's pairs: a kept pair with an undefined value then gives NaN).
    """
    a = np.asarray(a, dtype=float)
    s = np.asarray(s, dtype=float)
    n_combo = lay.ix.size
    if a.shape != (n_combo,) or s.shape != (n_combo,):
        raise ValueError(f"the asymmetries and the orientations need shape ({n_combo},), one per combination; "
                         f"got {a.shape} and {s.shape}")
    if not np.all(np.isnan(s) | (np.abs(s) == 1.0)):
        raise ValueError("an orientation is +1, -1 or NaN")
    oriented = s * a                                         # theta_P of each combination: s A, once
    valid = lay.combo >= 0
    values = np.where(valid, oriented[np.where(valid, lay.combo, 0)], np.nan) if n_combo else \
        np.full(lay.combo.shape, np.nan)
    defined = ~np.isnan(np.where(valid, values, 0.0)).any(axis=(1, 2))
    theta = values[:, 0, :]
    decoy_sum = np.where(valid[:, 1:, :], values[:, 1:, :], 0.0).sum(axis=1)
    decoy = np.where(valid[:, 0, :], decoy_sum / lay.n_decoys[:, None], np.nan)
    if pairs is None:
        kept = defined
    else:
        kept = np.asarray(pairs)
        if kept.dtype != bool or kept.shape != defined.shape:
            raise ValueError("pairs must be a boolean array with one entry per pair of the layout")
    return Contributions(lam=th.window(lam).lam, layout=lay, a=a, s=s, values=values, theta=theta, decoy=decoy,
                         kept=kept.copy(), n_undefined=int((~defined).sum()))


def with_asymmetry(con: Contributions, a) -> Contributions:
    """The contributions of ``con`` with other asymmetries: same pairs, matched sets, decoys and orientations.

    ``a`` (C,): unoriented asymmetries of the combinations of ``con.layout``, for instance A* of the truth
    curves at the window of ``con``.  The T of the result is then the DiD truth of the dataset
    (``sim.leadlag_truth``): each term is s_hat A*, with s_hat the orientation of the dataset's own curves.
    """
    return from_asymmetry(con.layout, a, con.s, con.lam, pairs=con.kept)


def contributions(m, matching: Matching, lams: Sequence[float] = LAMBDAS, *, gene_col=None,
                  lattice_last: bool = False) -> dict[float, Contributions]:
    """The contributions of M10 at every window, from one set of lattice curves (``leadlag.m10``).

    ``m``: the full-data curves of every gene involved (TFs, decoys, targets, controls), (2001, genes), or
    (genes, 2001) with ``lattice_last``; no batch axis.  ``matching``: controls and decoys of the analysed pair
    set.  ``gene_col``: the column of ``m`` of every row of the matching table (default: the row number).
    Every theta_P carries the orientation of its own pair on these curves.  Returns ``{lam: Contributions}``.
    """
    lay = layout(matching, gene_col)
    wins = [th.window(lam).lam for lam in lams]
    if lay.ix.size == 0:
        empty = np.zeros(0)
        return {lam: from_asymmetry(lay, empty, empty, lam) for lam in wins}
    stats = th.pair_statistics_windows(m, lay.ix, lay.iy, wins, spearman=False, lattice_last=lattice_last)
    if stats[wins[0]].a_p.ndim != 1:
        raise ValueError("M10 takes one set of curves, without a batch axis")
    return {lam: from_asymmetry(lay, stats[lam].a_p, stats[lam].s, lam) for lam in wins}


def _names(statistics, allowed: tuple) -> tuple:
    names = (statistics,) if isinstance(statistics, str) else tuple(statistics)
    for name in names:
        if name not in allowed:
            raise ValueError(f"{name!r} is not one of {allowed}")
    return names


def _windows(con) -> dict[float, Contributions]:
    """A mapping of windows from one :class:`Contributions` or a mapping of them, all on one layout."""
    wins = {con.lam: con} if isinstance(con, Contributions) else {c.lam: c for c in con.values()}
    if not wins:
        raise ValueError("no window given")
    first = next(iter(wins.values())).layout
    if any(c.layout is not first for c in wins.values()):
        raise ValueError("the windows must come from one layout (one matching)")
    return wins


# ----------------------------------------------------------------------------
# Permutation tests
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Result:
    """A Monte Carlo test of one statistic at one window.

    ``stat``: the observed statistic.  ``p``: its two-sided p-value.  ``draws``: the draws read (L under stopping,
    N of an enumeration, else B).  ``exceed``: the exceedances among them.  ``stopped``: the test stopped at its
    h-th exceedance.  ``exact``: every assignment was enumerated.  ``null`` (B or N,): the statistic of every draw
    made, also of those after the stopping draw.  ``centre``: the value that the deviations are taken from (0 for
    the permutations, the mean of the sets for M10u).  ``n_undefined``: values left out of the null statistics.
    """

    lam: float
    statistic: str
    unit: str
    stat: float
    p: float
    draws: int
    exceed: int
    stopped: bool
    exact: bool
    null: np.ndarray
    centre: float = 0.0
    n_undefined: int = 0

    def reject(self, level: float = ALPHA) -> bool:
        """The decision at ``level``: p <= level (False when the test has no p-value)."""
        return bool(decide(self.p, level))


def _no_result(lam: float, statistic: str, unit: str) -> Result:
    """The result of a test without a pair in its statistic.  For M10u (unit 'set') the centre is the mean of the
    sets, which does not exist then: NaN, not the 0 of the permutations."""
    return Result(lam=lam, statistic=statistic, unit=unit, stat=float("nan"), p=float("nan"), draws=0, exceed=0,
                  stopped=False, exact=False, null=np.zeros(0), centre=float("nan") if unit == "set" else 0.0)


def unit_table(con: Contributions, statistic: str = "T", unit: str = "gene") -> np.ndarray:
    """W (U, 1 + m): ``W[u, c]`` = the sum over the kept pairs of unit u of w_j term_j(c), 0 beyond the set.

    ``unit='gene'``: U = the targets of the ``Matching``; ``unit='pair'``: U = the pairs of the layout.  The
    observed statistic is the sum of column 0, and a draw that gives unit u the member pi(u) has the statistic
    sum_u W[u, pi(u)].  For every unit the mean of its row over its members is 0.
    """
    lay = con.layout
    if unit == "gene":
        of_pair, n_units = lay.pair_target, lay.target_sizes.size
    elif unit == "pair":
        of_pair, n_units = np.arange(lay.n_pairs), lay.n_pairs
    else:
        raise ValueError("unit must be 'gene' or 'pair'")
    terms, w = con.terms(statistic), con.weights(statistic)
    table = np.zeros((n_units, terms.shape[1]))
    k = con.kept
    np.add.at(table, of_pair[k], np.where(np.isnan(terms[k]), 0.0, w[k, None] * terms[k]))
    return table


def null_statistics(table: np.ndarray, choice: np.ndarray) -> np.ndarray:
    """The statistic of every draw: ``out[b]`` = sum_u ``table[u, choice[b, u]]``.  ``choice`` (B, U) int."""
    n_units = table.shape[0]
    cols = np.arange(n_units)
    out = np.empty(choice.shape[0])
    step = max(1, _BLOCK // max(1, n_units))
    for i in range(0, choice.shape[0], step):
        out[i:i + step] = table[cols, choice[i:i + step]].sum(axis=1)
    return out


def assignments(sizes, used, limit: int) -> np.ndarray | None:
    """Every assignment of a member to the units in use, or None when there are more than ``limit``.

    ``sizes`` (U,): the members of each unit; ``used`` (U,) bool: the units with a pair in the statistic (the
    others keep member 0, which changes nothing).  Returns int (N, U), N the product of the sizes in use, the
    observed assignment (all 0) first (``shared.resampling_rules`` (ii)).
    """
    sizes = np.asarray(sizes, dtype=np.int64)
    idx = np.flatnonzero(used)
    n = 1
    for k in sizes[idx]:
        n *= int(k)
        if n > limit:
            return None
    grid = np.zeros((n, sizes.size), dtype=np.int64)
    if idx.size:
        grid[:, idx] = np.stack(np.unravel_index(np.arange(n), tuple(int(k) for k in sizes[idx])), axis=1)
    return grid


def _two_sided(lam: float, statistic: str, unit: str, stat: float, null: np.ndarray, scale: float,
               h: int | None, exact: bool) -> Result:
    exceed = ~(np.abs(null) < abs(stat) - TIE_TOL * scale)
    if exact:
        b = int(np.count_nonzero(exceed))
        return Result(lam=lam, statistic=statistic, unit=unit, stat=stat, p=b / null.size, draws=int(null.size),
                      exceed=b, stopped=False, exact=True, null=null)
    p, used, b, stopped = sequential_p(exceed, h)
    return Result(lam=lam, statistic=statistic, unit=unit, stat=stat, p=p, draws=used, exceed=b, stopped=stopped,
                  exact=False, null=null)


def permutation_test(con, rng: np.random.Generator, statistics: Sequence[str] = ("T",), *, unit: str = "gene",
                     B: int = B_PERMUTATION, h: int | None = None) -> dict[float, dict[str, Result]]:
    """The permutation test of ``leadlag.m10`` for one or several statistics, at every window given.

    ``con``: a :class:`Contributions` or ``{lam: Contributions}`` of one layout.  ``rng``: the generator of this
    method's permutations.  ``statistics``: names among :data:`STATISTICS`; all use the same draws.  ``unit``:
    'gene' (a member per target gene, used in all of its pairs: M10 with 'T', M10_TF with 'Theta_TF') or 'pair'
    (an independent member per pair: M10_pair with 'Theta_TF').  ``B``: the number of draws (the application's
    10,000), or B_max with ``h``.  ``h``: None for a fixed B, or the number of exceedances of Besag-Clifford
    stopping (the simulation: ``h=H_STOP, B=1999``).  A window whose distinct assignments number at most ``B``
    is enumerated and takes no draw.  Returns ``{lam: {statistic: Result}}``.
    """
    wins = _windows(con)
    lay = next(iter(wins.values())).layout
    statistics = _names(statistics, STATISTICS)
    B = int(B)
    if B < 1:
        raise ValueError("the number of draws must be at least 1")
    if unit == "gene":
        sizes, of_pair = lay.target_sizes, lay.pair_target
    elif unit == "pair":
        sizes, of_pair = lay.n_members, np.arange(lay.n_pairs)
    else:
        raise ValueError("unit must be 'gene' or 'pair'")
    choice = None
    out: dict[float, dict[str, Result]] = {}
    for lam, c in wins.items():
        if not c.kept.any():
            out[lam] = {name: _no_result(lam, name, unit) for name in statistics}
            continue
        used = np.zeros(sizes.size, dtype=bool)
        used[of_pair[c.kept]] = True
        grid = assignments(sizes, used, B)
        if grid is None and choice is None:
            choice = rng.integers(0, sizes[None, :], size=(B, sizes.size))
        res = {}
        for name in statistics:
            table = unit_table(c, name, unit)
            null = null_statistics(table, choice if grid is None else grid)
            scale = float(np.abs(table).max(axis=1).sum())
            res[name] = _two_sided(lam, name, unit, c.statistic(name), null, scale, h, grid is not None)
        out[lam] = res
    return out


# ----------------------------------------------------------------------------
# M10u: unmatched sets of pool genes
# ----------------------------------------------------------------------------


def m10u(m, con, pool, rng: np.random.Generator, n_sets: int = N_SETS, *, decoy_term: bool = False,
         lattice_last: bool = False) -> dict[float, Result]:
    """M10u, the unmatched comparator of M10 (``sim.leadlag_m10``, ``leadlag.naive_methods``).

    The statistic is S, the mean over the J pairs of theta_P(a_j, g_j).  Each of ``n_sets`` sets replaces every
    target, in all of its pairs, by a gene drawn uniformly from ``pool``, without matching; every new pair
    carries the orientation of its own full-data curves.  The two-sided p-value is
    (1 + #{|S*_b - mean S*| >= |S - mean S*|}) / (n_sets + 1), the mean over the sets.

    ``m``: the lattice curves that the contributions were computed from, with the pool genes among its columns.
    ``con``: a :class:`Contributions` or ``{lam: Contributions}``.  ``pool`` (n_pool,): the columns of ``m`` of
    the pool genes.  ``decoy_term``: use D (theta_P minus the decoy mean) in the place of theta_P, observed and
    in the sets.  An undefined theta_P of a replaced pair leaves that pair out of the mean of its set (counted
    in ``n_undefined``); a set without a defined pair counts as an exceedance.  Returns ``{lam: Result}``.
    """
    wins = _windows(con)
    lay = next(iter(wins.values())).layout
    pool = np.asarray(pool)
    if pool.ndim != 1 or pool.size == 0 or pool.dtype.kind not in "iu":
        raise ValueError("pool must be a non-empty 1-d integer array of curve columns")
    n_sets = int(n_sets)
    if n_sets < 1:
        raise ValueError("M10u needs at least one set")
    name = "S_D" if decoy_term else "S"
    pick = rng.integers(0, pool.size, size=(n_sets, lay.target_sizes.size))
    if lay.n_pairs == 0:
        return {lam: _no_result(lam, name, "set") for lam in wins}

    y = pool[pick[:, lay.pair_target]].astype(np.int64)      # (n_sets, J0): the column that replaces each target
    x = np.where(lay.combo[:, :, 0] >= 0, lay.ix[np.maximum(lay.combo[:, :, 0], 0)], -1)   # (J0, 1 + r)
    if not decoy_term:
        x = x[:, :1]
    valid = x >= 0
    n_col = 1 + int(max(x.max(), pool.max()))
    code = (x[None, :, :] * n_col + y[:, :, None])[:, valid]                 # (n_sets, valid entries)
    distinct, inverse = np.unique(code, return_inverse=True)
    stats = th.pair_statistics_windows(m, distinct // n_col, distinct % n_col, list(wins), spearman=False,
                                       lattice_last=lattice_last)
    out = {}
    for lam, c in wins.items():
        if not c.kept.any():
            out[lam] = _no_result(lam, name, "set")
            continue
        theta = np.full((n_sets,) + valid.shape, np.nan)
        theta[:, valid] = stats[lam].theta_p[inverse].reshape(n_sets, -1)
        value = theta[:, :, 0]
        if decoy_term:
            value = value - np.where(valid[None, :, 1:], theta[:, :, 1:], 0.0).sum(axis=2) / lay.n_decoys[None, :]
        value = value[:, c.kept]                                             # (n_sets, J)
        has = ~np.isnan(value)
        count = has.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            null = np.where(has, value, 0.0).sum(axis=1) / count             # NaN for a set without a value
        observed = (c.d if decoy_term else c.theta)[c.kept, 0]
        stat = float(observed.sum() / observed.size)
        centre = float(np.nanmean(null)) if np.any(count > 0) else float("nan")
        scale = max(abs(stat), float(np.nanmax(np.abs(null), initial=0.0)))
        exceed = ~(np.abs(null - centre) < abs(stat - centre) - TIE_TOL * scale)
        p, used, b, _ = sequential_p(exceed, None)
        out[lam] = Result(lam=lam, statistic=name, unit="set", stat=stat, p=p, draws=used, exceed=b, stopped=False,
                          exact=False, null=null, centre=centre, n_undefined=int((~has).sum()))
    return out


# ----------------------------------------------------------------------------
# Bootstrap intervals
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Interval:
    """A percentile bootstrap interval of one statistic.  ``draws`` (B,): the statistic of every resample;
    ``n_redrawn``: the resamples drawn again because their weights summed to 0 (not part of ``draws``)."""

    lam: float
    statistic: str
    estimate: float
    lo: float
    hi: float
    B: int
    n_redrawn: int
    draws: np.ndarray

    def covers(self, value: float) -> bool:
        """lo <= value <= hi (False when the interval or the value is NaN)."""
        return bool(self.lo <= value <= self.hi)


def multiplicities(rng: np.random.Generator, n_units: int, n_draws: int) -> np.ndarray:
    """Resampling counts: int (n_draws, n_units), row b the number of times each unit is drawn when ``n_units``
    units are drawn with replacement from the ``n_units``.  One call ``rng.integers(0, n_units, size=(n_draws,
    n_units))``."""
    idx = rng.integers(0, n_units, size=(n_draws, n_units))
    flat = (idx + n_units * np.arange(n_draws, dtype=np.int64)[:, None]).ravel()
    return np.bincount(flat, minlength=n_draws * n_units).reshape(n_draws, n_units)


def pair_weights(c_tf, c_target, of_tf, of_target) -> np.ndarray:
    """Pigeonhole weights (n, J): the product of the multiplicities of the pair's TF and of its target.

    ``c_tf`` (n, A) or None (target-only bootstrap: the weight is the target's multiplicity); ``c_target``
    (n, G); ``of_tf``, ``of_target`` (J,): positions of the pair's TF and target among the resampled units.
    """
    w = np.asarray(c_target)[:, of_target].astype(float)
    if c_tf is not None:
        w *= np.asarray(c_tf)[:, of_tf]
    return w


def bootstrap_multiplicities(of_tf, of_target, rng: np.random.Generator, B: int, *,
                             two_way: bool = True) -> tuple[np.ndarray | None, np.ndarray, int]:
    """The multiplicities of B resamples of the TFs and of the targets: ``(c_tf, c_target, n_redrawn)``.

    ``of_tf``, ``of_target`` (J,): for each pair the position 0..A-1 of its TF and 0..G-1 of its target among the
    resampled units (every position occurs).  ``c_tf`` (B, A) (None unless ``two_way``) and ``c_target`` (B, G).
    A resample whose pair weights sum to 0 is drawn again, ``n_redrawn`` times in all (see the module docstring
    for the order of the draws).
    """
    of_tf = np.asarray(of_tf, dtype=np.int64)
    of_target = np.asarray(of_target, dtype=np.int64)
    B = int(B)
    if B < 1 or of_tf.size == 0 or of_tf.shape != of_target.shape:
        raise ValueError("a bootstrap needs at least one resample and one pair")
    n_tfs, n_targets = int(of_tf.max()) + 1, int(of_target.max()) + 1
    c_tf = np.empty((B, n_tfs), dtype=np.int64) if two_way else None
    c_target = np.empty((B, n_targets), dtype=np.int64)
    todo = np.arange(B)
    n_redrawn = 0
    step = max(1, _BLOCK // of_tf.size)
    while todo.size:
        a = multiplicities(rng, n_tfs, todo.size) if two_way else None
        g = multiplicities(rng, n_targets, todo.size)
        empty = np.concatenate([pair_weights(None if a is None else a[i:i + step], g[i:i + step], of_tf,
                                             of_target).sum(axis=1) == 0 for i in range(0, todo.size, step)])
        if two_way:
            c_tf[todo] = a
        c_target[todo] = g
        n_redrawn += int(empty.sum())
        todo = todo[empty]
    return c_tf, c_target, n_redrawn


def weighted_means(c_tf, c_target, of_tf, of_target, terms) -> np.ndarray:
    """The statistic of every resample, (B, K): sum_j w_bj term_j / sum_j w_bj with the weights of
    :func:`pair_weights` and the fixed pair terms ``terms`` (J, K)."""
    terms = np.asarray(terms, dtype=float)
    n = np.asarray(c_target).shape[0]
    out = np.empty((n, terms.shape[1]))
    step = max(1, _BLOCK // max(1, terms.shape[0]))
    for i in range(0, n, step):
        w = pair_weights(None if c_tf is None else c_tf[i:i + step], c_target[i:i + step], of_tf, of_target)
        out[i:i + step] = (w @ terms) / w.sum(axis=1)[:, None]
    return out


def bootstrap_draws(terms, pair_tf, pair_target, rng: np.random.Generator, B: int, *,
                    two_way: bool = True) -> tuple[np.ndarray, int]:
    """The statistic of B bootstrap resamples: ``(values, n_redrawn)``, ``values`` (B,) or (B, K).

    ``terms`` (J,) or (J, K): the fixed pair terms of K statistics.  ``pair_tf``, ``pair_target`` (J,): labels
    (integers or strings) of the TF and of the target of each pair; the resampled units are the distinct labels
    in sorted order.  ``two_way``: resample TFs and targets independently (the pigeonhole bootstrap), else the
    targets only.
    """
    terms = np.asarray(terms, dtype=float)
    flat = terms.ndim == 1
    terms = terms.reshape(terms.shape[0], -1)
    of_tf = np.unique(np.asarray(pair_tf), return_inverse=True)[1].reshape(-1)
    of_target = np.unique(np.asarray(pair_target), return_inverse=True)[1].reshape(-1)
    if of_tf.shape != (terms.shape[0],) or of_target.shape != (terms.shape[0],):
        raise ValueError("terms, pair_tf and pair_target must have one entry per pair")
    c_tf, c_target, n_redrawn = bootstrap_multiplicities(of_tf, of_target, rng, B, two_way=two_way)
    values = weighted_means(c_tf, c_target, of_tf, of_target, terms)
    return (values[:, 0] if flat else values), n_redrawn


def _percentiles(draws: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    tail = (1.0 - float(level)) / 2.0
    lo, hi = np.quantile(draws, [tail, 1.0 - tail], axis=0)
    return lo, hi


def _intervals(con, rng, B: int, statistics: Sequence[str], level: float,
               two_way: bool) -> dict[float, dict[str, Interval]]:
    wins = _windows(con)
    statistics = _names(statistics, EDGE_STATISTICS)
    out: dict[float, dict[str, Interval]] = {}
    drawn: dict[bytes, tuple] = {}
    for lam, c in wins.items():
        lay, k = c.layout, c.kept
        if not k.any():
            out[lam] = {name: Interval(lam, name, float("nan"), float("nan"), float("nan"), int(B), 0, np.zeros(0))
                        for name in statistics}
            continue
        of_tf = np.unique(lay.pair_tf[k], return_inverse=True)[1].reshape(-1)
        of_target = np.unique(lay.pair_target[k], return_inverse=True)[1].reshape(-1)
        key = k.tobytes()
        if key not in drawn:                                 # the weights depend on the pairs only
            drawn[key] = bootstrap_multiplicities(of_tf, of_target, rng, B, two_way=two_way)
        c_tf, c_target, n_redrawn = drawn[key]
        terms = np.column_stack([c.pair_terms(name)[k] for name in statistics])
        values = weighted_means(c_tf, c_target, of_tf, of_target, terms)
        lo, hi = _percentiles(values, level)
        out[lam] = {name: Interval(lam, name, c.statistic(name), float(lo[i]), float(hi[i]), int(B), n_redrawn,
                                   values[:, i]) for i, name in enumerate(statistics)}
    return out


def pigeonhole_interval(con, rng: np.random.Generator, B: int = B_BOOTSTRAP,
                        statistics: Sequence[str] = EDGE_STATISTICS,
                        level: float = LEVEL) -> dict[float, dict[str, Interval]]:
    """The two-way pigeonhole bootstrap interval of ``leadlag.m10`` at every window given.

    TFs and target genes of the J pairs are resampled with replacement, independently; a pair weighs the product
    of the two multiplicities; the pair terms are fixed.  ``B``: resamples (the application's 2,000; 500 in the
    simulation).  ``statistics``: among 'T', 'Theta_TF', 'Theta_decoy'; all use the same resamples.  Returns
    ``{lam: {statistic: Interval}}`` with the percentile interval of ``level``.
    """
    return _intervals(con, rng, B, statistics, level, True)


def target_bootstrap_interval(con, rng: np.random.Generator, B: int = B_BOOTSTRAP,
                              statistics: Sequence[str] = EDGE_STATISTICS,
                              level: float = LEVEL) -> dict[float, dict[str, Interval]]:
    """The target-only bootstrap interval, the comparator of ``sim.leadlag_m10``: the target genes are resampled
    with replacement and a pair weighs its target's multiplicity.  Arguments and result as
    :func:`pigeonhole_interval`."""
    return _intervals(con, rng, B, statistics, level, False)


def pooled_pigeonhole(cons: Sequence[Contributions], tf_ids: Sequence, target_ids: Sequence,
                      rng: np.random.Generator, B: int = B_BOOTSTRAP, statistic: str = "T",
                      level: float = LEVEL) -> Interval:
    """The pigeonhole interval of the pooled T over lineages, genes resampled once per draw for all lineages.

    ``cons``: one :class:`Contributions` per lineage, at one window.  ``tf_ids[i]`` (A_i,) and ``target_ids[i]``
    (G_i,): the gene ids of the TFs and of the targets of lineage i, in the order of its ``Matching.tfs`` and
    ``Matching.targets``.  A gene has one TF multiplicity and one target multiplicity per draw, used in every
    lineage in which it has a pair.  The estimate is sum_L J_L T_L / sum_L J_L; it is not tested
    (``leadlag.confirmatory``).
    """
    if statistic not in EDGE_STATISTICS:
        raise ValueError(f"the pooled interval is for {EDGE_STATISTICS}, not {statistic!r}")
    if not (len(cons) == len(tf_ids) == len(target_ids)) or not cons:
        raise ValueError("one set of contributions, of TF ids and of target ids per lineage")
    if len({c.lam for c in cons}) != 1:
        raise ValueError("the lineages must be pooled at one window")
    terms, tf, target = [], [], []
    for c, a_id, g_id in zip(cons, tf_ids, target_ids):
        k = c.kept
        terms.append(c.pair_terms(statistic)[k])
        tf.append(np.asarray(a_id).astype(str)[c.layout.pair_tf[k]])
        target.append(np.asarray(g_id).astype(str)[c.layout.pair_target[k]])
    terms = np.concatenate(terms)
    lam = cons[0].lam
    if terms.size == 0:
        return Interval(lam, statistic, float("nan"), float("nan"), float("nan"), int(B), 0, np.zeros(0))
    values, n_redrawn = bootstrap_draws(terms, np.concatenate(tf), np.concatenate(target), rng, B)
    lo, hi = _percentiles(values, level)
    estimate = pooled_statistic([c.statistic(statistic) for c in cons], [c.J for c in cons])
    return Interval(lam, statistic, estimate, float(lo), float(hi), int(B), n_redrawn, values)
