"""The C3 analysis of one dataset as blocks that the simulation and the application compose.

A block takes plain arrays: the expression matrix ``X`` ``(n, p)`` (cells in rows, genes in id order with the
``n_tf`` TFs first), optional ``donor`` and ``block`` codes per cell, the ``Streams`` object of the dataset and its
tie keys.  It knows nothing of a simulation design: the caller chooses which blocks run on which dataset and turns
the results into table rows.  Every result is a named object whose fields are listed in its docstring, with the
wall time of its sections (``time.perf_counter``) in ``timings``.

Blocks and the keys they follow (``PRESPECIFIED`` of ``sagmb.common``):

* :func:`observe` (:func:`network` for any score matrix): the constant-gene rule, midranks, S1, the edge list at
  the largest budget from one selection, the statistics at every kappa and the degrees with the analytic
  expectations of the size formula (``motifs.objects``, ``motifs.scores``, ``motifs.budget``,
  ``motifs.statistics``, ``motifs.size_formula``).
* :func:`graph_tests`: the graph nulls N1, N1b, N3 and N3b of one network with the mixing rule, the Monte Carlo
  p-values of Tri (and of M under N1 and N1b) at B and from the first 39 graphs, the ratio R_N (estimand E1) and
  the c^2 of the jackknife (``motifs.graph_nulls``, ``shared.p_value_empirical``, ``motifs.estimands``,
  ``sim.motifs_methods``); :func:`n3b_mean` is the N3b mean of any graph at a given length, without the rule.
* :func:`n4_block`: the N4_k fit, its replicates with their inner N3b graphs, theta, theta^cal and theta^M
  (E2-E4) and the Monte Carlo tests of the N4 world (``motifs.n4`` (1)-(5), (7), ``motifs.estimands``).
* :func:`jackknife_block`: the leave-one-donor-out jackknife of S1 with common random numbers, its intervals and
  labels, for one or several k from one pass over the folds (``motifs.jackknife``, ``motifs.labels``).
* :func:`s2_block`: the same analysis for S2 with N4^W at one kappa (``motifs.scores``, ``motifs.n4`` (9)).
* :func:`closure_tests`, :func:`fold_closure`, :func:`closure_block`: the factor-adjusted triangle-closure test
  with donor folds or pseudo-donor groups and its Fisher-z reference (``motifs.closure_test``, estimand E9).
* :func:`n4r_block`: N4+R and N4+R_noTT with theta^+R (``motifs.n4_plus_r``, ``sim.motifs_methods``, E8).
* :func:`variant_tests`: the factor-adjusted score and the Ledoit-Wolf partial correlation under N3b
  (``motifs.scores``, ``sim.motifs_methods``).
* :func:`k_values`: k_hat, k_ct, k* and the k of the core-set member (``motifs.k_choice``,
  ``motifs.robustness``).

Rules that hold across the blocks:

* **Every draw has its label.**  A null graph, a replicate draw and an inner graph are functions of the data and
  of their label in ``Streams``, so no result depends on the order in which blocks, values of k or folds run, and a
  block that is run again gives the same numbers.
* **Chain length.**  The mixing rule of ``motifs.graph_nulls`` runs where the caller asks for it
  (``graph_tests(..., mix=True)``, in the plan at kappa = 10).  The length it leaves in force for a null and a
  score (``NullResult.factor``) is passed by the caller, as ``factor``, to every other graph of that null and
  score of the dataset: the same null at another kappa, the inner graphs of the N4 replicates and the fold graphs
  and fold replicates of the jackknife.  A block that is given the observed N3b graphs refuses a ``factor`` that
  is not theirs.
* **Common random numbers** (``motifs.jackknife``).  Replicate b of a k is one draw (F_b, E_b) on the label
  ``streams.n4(k, b)``: the full data use all its rows, fold -d the rows of its cells with its own fit, and N4^W
  the same draw.  The inner graphs of replicate b have the labels ``streams.n4cal(k, b, j, kappa)`` in the full
  data, in every fold and for S2.  The N3b graphs of the observed fold networks have their own labels
  (``streams.graph_null(score, kappa, "n3b", g, fold=d)``, d the donor code).
* **Non-finite values.**  A zero triangle count under a log, or a fold whose fit raises a numerical error, gives
  NaN estimates and a non-finite interval with the label 'not finite'; no block raises for such data.  Wrong
  shapes and arguments that do not fit together are errors.
* **Memory.**  A block holds the dataset, at most the draws it is asked to keep (``keep``; one draw is n x (p + k)
  float32) and one latent correlation (p x p float32) per fit in hand; fold fits are dropped fold by fold.

The Monte Carlo tests of the N4 world (:func:`n4_block`, :func:`s2_block`, :func:`n4r_block`) compare the observed
statistic with the replicates by ``swaps.mc_p``.  For the calibrated ratio Tri / E_N3b[Tri | G] the observed value
takes the mean of the first 20 of the observed N3b graphs, so that it is computed like the ratio of a replicate
(20 inner graphs); the estimate theta^cal takes all the observed graphs.

The latent correlation is computed by :func:`latent`, which gives the values of ``copula.latent`` from midranks
that the block has already (the normal scores are read from the same table).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Mapping, NamedTuple, Sequence

import numpy as np
from scipy.sparse.linalg import ArpackError
from scipy.special import ndtri

from sagmb.motifs import closure, copula, graph, jackknife, k_choice, labels, n4, n4r, n4w, scores, size_formula, swaps

B_GRAPH = 199                  # graphs of a graph null per dataset, score and kappa in simulation
B_FIRST = 39                   # sim.motifs_methods: power is compared on the first 39 of the B graphs
B_N4 = 39                      # replicates of a data-level null in simulation
B_FOLD = 10                    # replicates per jackknife fold: the first B_FOLD full-data draws
STATISTICS = ("theta", "theta_cal")
FIT_FIELDS = ("iterations", "converged", "n_heywood", "n_nonpositive", "n_scaled", "n_pi_clipped", "n_constant",
              "n_lower_clip")
FIT_FAILURES = (np.linalg.LinAlgError, ArpackError, FloatingPointError, ZeroDivisionError)


class _Clock:
    """Wall time of the sections of a block: ``lap(name)`` adds the time since the last lap to ``t[name]``."""

    def __init__(self) -> None:
        self.t: dict[str, float] = {}
        self._last = time.perf_counter()

    def lap(self, name: str) -> None:
        now = time.perf_counter()
        self.t[name] = self.t.get(name, 0.0) + now - self._last
        self._last = now


def _kappa_index(kappas: Sequence, kappa) -> int:
    for i, value in enumerate(kappas):
        if float(value) == float(kappa):
            return i
    raise KeyError(f"kappa {kappa!r} is not one of {tuple(kappas)}")


def _has_kappa(kappas: Sequence, kappa) -> bool:
    return any(float(value) == float(kappa) for value in kappas)


# ----------------------------------------------------------------------------
# Block 1: the observed network
# ----------------------------------------------------------------------------


@dataclass
class Observed:
    """The network of one score on one dataset at every kappa asked.

    ``score``: the score token of the stream labels ('s1', 's2', 'fadj', 'lw').  ``n``, ``n_tf``, ``p``: cells,
    TFs, genes.  ``keys``: the tie keys of the dataset (one per pair of C).  ``kappas`` and ``Ks``: the budgets
    per TF and the edge budgets K, same order.  ``excluded``: bool ``(p,)``, the constant genes (no ranked pair);
    ``n_const`` their number.  ``edges``: the edge list at the largest budget in decreasing order of (score,
    key), so the graph at budget K is ``edges[:K]``.  Per kappa, in the order of ``kappas``: ``stats``
    (``graph.Stats``: tri, t2, t3, m, wedges, transitivity), ``tau`` (the K-th largest score; NaN with fewer
    edges), ``degrees`` (``size_formula.Degrees``: deg, d_tt, d_tn, d_c), ``n3`` (the analytic E[Tri] under N3)
    and ``n3b`` (``size_formula.N3b``: t3, t2, mu).  ``ranks``: the midranks float32 ``(n, p)`` of the dataset
    (S1 only, when kept).  ``timings``: seconds per section.
    """
    score: str
    n: int
    n_tf: int
    p: int
    keys: np.ndarray
    kappas: tuple
    Ks: tuple
    excluded: np.ndarray
    n_const: int
    edges: np.ndarray
    stats: tuple
    tau: tuple
    degrees: tuple
    n3: tuple
    n3b: tuple
    ranks: np.ndarray | None = None
    timings: dict = field(default_factory=dict)

    def index(self, kappa) -> int:
        """The position of ``kappa`` in ``kappas``."""
        return _kappa_index(self.kappas, kappa)

    def K(self, kappa) -> int:
        return self.Ks[self.index(kappa)]

    def edges_at(self, kappa) -> np.ndarray:
        """The edge list of G_K at ``kappa``."""
        return self.edges[:self.K(kappa)]

    def stat(self, kappa) -> graph.Stats:
        return self.stats[self.index(kappa)]


def network(S: np.ndarray, n_tf: int, keys: np.ndarray, kappas: Sequence, excluded: np.ndarray | None = None,
            score: str = "s1", n: int = 0) -> Observed:
    """The networks of the score matrix ``S`` ``(n_tf, p)`` at the budgets ``kappas``: one ``graph.top_edges``
    call at the largest budget with the tie keys ``keys`` (the pairs of an ``excluded`` gene are not ranked), then
    the statistics, the threshold and the degrees with their analytic expectations at each kappa."""
    S = np.asarray(S)
    n_tf, p = int(n_tf), S.shape[1]
    kappas = tuple(kappas)
    if not kappas:
        raise ValueError("at least one kappa is needed")
    Ks = graph.budgets(n_tf, kappas)
    excluded = np.zeros(p, dtype=np.bool_) if excluded is None else np.asarray(excluded, dtype=np.bool_)
    edges = graph.top_edges(S, keys, max(Ks), excluded)
    stats, tau, degrees, n3, n3b = [], [], [], [], []
    for K in Ks:
        e = edges[:K]
        stats.append(graph.stats(e, n_tf, p))
        tau.append(float(S[e[-1, 0], e[-1, 1]]) if 0 < K == len(e) else math.nan)
        d = size_formula.degrees(e, n_tf, p)
        degrees.append(d)
        n3.append(size_formula.n3_expectation(d.deg))
        n3b.append(size_formula.n3b_expectation(d.d_tt, d.d_tn, d.d_c))
    return Observed(str(score), int(n), n_tf, p, keys, kappas, tuple(Ks), excluded, int(np.count_nonzero(excluded)),
                    edges, tuple(stats), tuple(tau), tuple(degrees), tuple(n3), tuple(n3b))


def observe(X: np.ndarray, n_tf: int, keys: np.ndarray, kappas: Sequence = (graph.KAPPA_PRIMARY,),
            keep_ranks: bool = True) -> Observed:
    """The observed S1 networks of the dataset ``X`` at the budgets ``kappas`` (``motifs.objects``,
    ``motifs.scores``, ``motifs.budget``, ``motifs.statistics``).

    Constant genes (fewer than 5 nonzero cells), midranks, S1 = |Spearman| with s = 0 for the pairs of a constant
    gene, then :func:`network`.  The midranks are kept in ``Observed.ranks`` unless ``keep_ranks`` is False (the
    latent correlation and the Ledoit-Wolf score read them); no score matrix is kept.
    """
    clock = _Clock()
    X = np.asarray(X)
    excluded = graph.constant_genes(X)
    R = scores.midranks(X)
    clock.lap("ranks")
    S = n4.s1_values(R, excluded, n_tf)
    clock.lap("score")
    obs = network(S, n_tf, keys, kappas, excluded, "s1", X.shape[0])
    clock.lap("network")
    obs.ranks = R if keep_ranks else None
    obs.timings = clock.t
    return obs


def latent(X: np.ndarray, ranks: np.ndarray | None = None) -> copula.Latent:
    """The latent correlation of ``X``, steps (1) to (3) of ``motifs.n4``: the values of ``copula.latent(X)``.

    ``ranks`` are the midranks of ``X`` (``scores.midranks``; computed when not given).  Twice a midrank is an
    integer, so the normal scores Phi^-1(r / (n + 1)) are read from the table that ``copula.normal_scores`` uses
    and are the same float32 values; the rest is ``copula.normal_corr`` and the bridge.  A block that has ranked
    the cells for S1 does not rank them again.
    """
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("a non-empty (cells, genes) matrix is needed")
    n, p = X.shape
    R = scores.midranks(X) if ranks is None else np.asarray(ranks)
    if R.shape != (n, p):
        raise ValueError("ranks must be the midranks of X")
    table = np.zeros(2 * n + 2)
    table[1:-1] = ndtri(np.arange(1, 2 * n + 1) / (2.0 * (n + 1)))
    table = table.astype(np.float32)
    W = np.empty((n, p), dtype=np.float32)
    step = max(1, 2_000_000 // n)
    for lo in range(0, p, step):
        W[:, lo:lo + step] = table[(R[:, lo:lo + step] * 2.0).astype(np.int32)]
    n_constant = int(np.count_nonzero(copula.constant_columns(W)))
    return copula.latent_from_corr(copula.normal_corr(W), copula.zero_fractions(X), n, n_constant)


# ----------------------------------------------------------------------------
# Block 2: graph nulls
# ----------------------------------------------------------------------------


class PValues(NamedTuple):
    """Monte Carlo p-values of one statistic (``shared.p_value_empirical``): ``up`` = (1 + #{null >= obs}) /
    (B + 1), ``low`` the same with <=, ``two`` = min(1, 2 min(up, low)).  All NaN when the observed value or a
    null value is not finite."""
    up: float
    low: float
    two: float


class NullMean(NamedTuple):
    """E_N3b[Tri | G] over ``B`` graphs at ``factor`` x |E| attempts and the variance ``c2`` of Tri / mean Tri."""
    mean: float
    c2: float
    B: int
    factor: float


@dataclass
class NullResult:
    """One graph null of one network.

    ``null`` ('n1', 'n1b', 'n3', 'n3b'), ``score``, ``kappa``, ``K`` (edges of the graph), ``B`` (null graphs).
    ``factor``: the chain length in force, in attempts per edge (per arc for N1 and N1b); ``mixed``: whether the
    mixing rule ran; ``steps``: its logged comparisons (``swaps.Step``: factor_a, factor_b, mean_a, mean_b, sd_a,
    sd_b, threshold, failed), empty without the rule.  ``tri_obs``, ``m_obs``: Tri and M of the graph.  Arrays
    ``(B,)`` of the null graphs: ``tri``, ``m`` (under N1 and N1b the feedback count of the legacy counter, the
    statistic of their M test; constant under N3 and N3b), ``ffl`` and ``self_loops`` (N1 and N1b; -1 otherwise),
    ``accept`` (the accepted share of the attempts of each chain).  ``mean`` and ``sd`` (divisor B - 1) of Tri
    over the null graphs, ``ratio`` = R_N = Tri_obs / mean, ``c2`` = the variance of Tri_g / mean_g Tri_g
    (divisor B - 1; NaN when the mean is 0), ``accept_rate`` the mean of ``accept``.  ``p_tri`` and
    ``p_tri_first``: the Monte Carlo p-values of Tri at B and from the first 39 graphs; ``p_m``, ``p_m_first``:
    the same for M under N1 and N1b (None under N3 and N3b), with ``m_mean`` the null mean of M.  ``formula``: the
    analytic expectation of Tri of the size formula for the graph (N3: Newman's form; N3b: mu_0 with its parts
    ``formula_t2`` and ``formula_t3``; NaN where there is none).  ``seconds``: wall time of the null.
    """
    null: str
    score: str
    kappa: float
    K: int
    B: int
    factor: float
    mixed: bool
    steps: tuple
    tri_obs: int
    m_obs: int
    tri: np.ndarray
    m: np.ndarray
    ffl: np.ndarray
    self_loops: np.ndarray
    accept: np.ndarray
    mean: float
    sd: float
    ratio: float
    c2: float
    accept_rate: float
    p_tri: PValues
    p_tri_first: PValues
    p_m: PValues | None
    p_m_first: PValues | None
    m_mean: float
    formula: float
    formula_t2: float
    formula_t3: float
    seconds: float


def graph_labels(streams, score: str, kappa, null: str, B: int, fold: int | None = None) -> list[str]:
    """The labels of the ``B`` graphs of a graph null (of the fold ``fold`` when given)."""
    return [streams.graph_null(score, kappa, null, g, fold) for g in range(int(B))]


def mix_labels(streams, score: str, null: str) -> list[str]:
    """The labels of the 100 extra graphs of the mixing rule (0-49 at 300|E|, 50-99 at 1,000|E| attempts)."""
    return [streams.graph_null_mix(score, null, g) for g in range(swaps.MIX_GRAPHS * len(swaps.MIX_FACTORS))]


def _mc(obs: float, values) -> PValues:
    v = np.asarray(values, dtype=np.float64).ravel()
    if not (math.isfinite(float(obs)) and bool(np.all(np.isfinite(v)))):
        return PValues(math.nan, math.nan, math.nan)
    return PValues(*swaps.mc_p(float(obs), v))


def _mean_c2(tri) -> tuple[float, float]:
    """Mean of Tri over null graphs and the variance (divisor B - 1) of Tri / mean Tri, as ``swaps.null_mean``."""
    tri = np.asarray(tri)
    mean = float(tri.mean()) if tri.size else math.nan
    if tri.size < 2 or not mean > 0:
        return mean, math.nan
    return mean, float(tri.var(ddof=1)) / mean ** 2


def _length(null: str, factor) -> float:
    if factor is None:
        return swaps.ATTEMPTS[null]
    if isinstance(factor, Mapping):
        return factor.get(null, swaps.ATTEMPTS[null])
    return factor


def n3b_mean(edges: np.ndarray, n_tf: int, p: int, names: Sequence[str], factor: float = 100) -> NullMean:
    """E_N3b[Tri | G] and c^2 of the graph ``edges`` over one N3b graph per label of ``names`` at ``factor`` x
    |E| attempts, without the mixing rule: the null of another kappa, of a fold network or of a replicate network
    at the length in force for the dataset (``swaps.null_mean``)."""
    names = list(names)
    mean, c2 = swaps.null_mean(edges, n_tf, p, names, factor)
    return NullMean(mean, c2, len(names), float(factor))


def graph_tests(obs: Observed, streams, kappa=graph.KAPPA_PRIMARY, nulls: Sequence[str] = swaps.NULLS,
                B: int = B_GRAPH, score: str | None = None, mix: bool = True, edges: np.ndarray | None = None,
                factor=None, draw: Callable | None = None) -> dict[str, NullResult]:
    """The graph nulls ``nulls`` of the network of ``obs`` at ``kappa``: a dict null -> :class:`NullResult`.

    Each null draws ``B`` graphs on the labels ``streams.graph_null(score, kappa, null, g)`` (``score``: default
    the token of ``obs``).  With ``mix`` the mixing rule of ``motifs.graph_nulls`` runs for every null asked
    (``swaps.mixing`` with the labels ``streams.graph_null_mix(score, null, g)``): the result holds the graphs at
    the length in force, that length (``factor``) and the logged steps.  Without it the chains make ``factor`` x
    |E| attempts: None is each null's own length (``swaps.ATTEMPTS``), a number holds for every null asked, a dict
    null -> length for the nulls it names.  The caller passes the lengths that the rule left in force at
    kappa = 10 to the other graphs of the same null and score.

    ``edges`` tests another graph than ``obs.edges_at(kappa)`` on the gene set of ``obs`` (a network of another
    score, with its own ``score`` token).  ``draw`` replaces ``swaps.null_draws`` (same arguments); the tests use
    it.

    The M test of N1 and N1b compares M_obs with the feedback count of the legacy counter on each null graph
    (``swaps.Draws.m``); ``self_loops`` is returned, so the count of reciprocated TF pairs without self-loops is
    ``m - self_loops // 2``.
    """
    score = obs.score if score is None else score
    n_tf, p = obs.n_tf, obs.p
    if edges is None:
        edges, st = obs.edges_at(kappa), obs.stat(kappa)
    else:
        edges = np.asarray(edges)
        st = graph.stats(edges, n_tf, p)
    if mix and factor is not None:
        raise ValueError("the mixing rule sets the chain length: give factor only with mix=False")
    deg = size_formula.degrees(edges, n_tf, p)
    out = {}
    for null in nulls:
        start = time.perf_counter()
        names = graph_labels(streams, score, kappa, null, B)
        if mix:
            mixed = swaps.mixing(edges, n_tf, p, null, names, mix_labels(streams, score, null), draw)
            draws, length, steps = mixed.draws, mixed.factor, mixed.steps
        else:
            length = _length(null, factor)
            draws = (swaps.null_draws if draw is None else draw)(edges, n_tf, p, null, names, length)
            steps = ()
        tri = np.asarray(draws.tri)
        mean, c2 = _mean_c2(tri)
        directed = null in ("n1", "n1b")
        formula, t2, t3 = math.nan, math.nan, math.nan
        if null == "n3":
            formula = size_formula.n3_expectation(deg.deg)
        elif null == "n3b":
            t3, t2, formula = size_formula.n3b_expectation(deg.d_tt, deg.d_tn, deg.d_c)
        out[null] = NullResult(
            null=null, score=score, kappa=kappa, K=len(edges), B=int(tri.size), factor=float(length),
            mixed=bool(mix), steps=tuple(steps), tri_obs=int(st.tri), m_obs=int(st.m), tri=tri,
            m=np.asarray(draws.m), ffl=np.asarray(draws.ffl), self_loops=np.asarray(draws.self_loops),
            accept=np.asarray(draws.accept), mean=mean, sd=float(tri.std(ddof=1)) if tri.size > 1 else math.nan,
            ratio=st.tri / mean if mean > 0 else math.nan, c2=c2,
            accept_rate=float(np.mean(draws.accept)) if tri.size else math.nan,
            p_tri=_mc(st.tri, tri), p_tri_first=_mc(st.tri, tri[:B_FIRST]),
            p_m=_mc(st.m, draws.m) if directed else None,
            p_m_first=_mc(st.m, np.asarray(draws.m)[:B_FIRST]) if directed else None,
            m_mean=float(np.mean(draws.m)) if tri.size else math.nan, formula=float(formula),
            formula_t2=float(t2), formula_t3=float(t3), seconds=time.perf_counter() - start)
    return out


# ----------------------------------------------------------------------------
# Block 3: N4
# ----------------------------------------------------------------------------


@dataclass
class N4Result:
    """A data-level null (N4_k for S1, N4^W_k for S2) on one dataset: the fit, the replicate statistics, the
    estimates and the Monte Carlo tests.  Arrays over the budgets are in the order of ``kappas``.

    ``score`` ('s1' or 's2'), ``k``, ``B`` (replicates), ``ranks`` ('pit' or 'exact'), ``factor`` (the length of
    the inner N3b chains), ``kappas`` and ``Ks`` (the budgets with replicate statistics), ``kappas_inner`` (those
    with inner graphs and so with theta^cal).  ``model``: the fit (``n4.Model``; ``model.info`` holds
    iterations, converged, n_heywood, n_nonpositive, n_pi_clipped, n_constant, n_lower_clip, n_scaled; for S2 the
    ``n4w.ModelW`` without its matrices).  ``tri_obs``, ``m_obs`` ``(n_kappa,)``: the observed statistics.
    Replicates, ``(B, n_kappa)``: ``tri``, ``m``, ``null_mean`` and ``null_c2`` (the N3b mean of Tri over the 20
    inner graphs and the variance of Tri / mean Tri; NaN without inner graphs); ``n_const`` ``(B,)`` constant
    genes of each replicate.  Observed N3b graphs at the inner budgets, ``(n_kappa,)``: ``obs_mean`` (all graphs),
    ``obs_mean_first`` (the first 20), ``obs_c2``, ``obs_B`` (their number; 0 and NaN elsewhere).  Estimates
    ``(n_kappa,)``: ``theta`` (E2), ``theta_cal`` (E3; NaN without inner graphs), ``theta_m`` (E4); NaN when a
    count under a log is 0.  Monte Carlo tests against the B replicates, one :class:`PValues` per kappa:
    ``p_tri`` (Tri), ``p_m`` (M), ``p_cal`` (Tri / E_N3b[Tri | G], the observed ratio with ``obs_mean_first``;
    NaN without inner graphs or with a non-finite ratio).  ``draws``: the first ``keep`` draws ``(F, E)``, in
    replicate order.  ``timings``: seconds per section.
    """
    score: str
    k: int
    B: int
    ranks: str
    factor: float
    kappas: tuple
    Ks: tuple
    kappas_inner: tuple
    model: object
    tri_obs: np.ndarray
    m_obs: np.ndarray
    tri: np.ndarray
    m: np.ndarray
    null_mean: np.ndarray
    null_c2: np.ndarray
    n_const: np.ndarray
    obs_mean: np.ndarray
    obs_mean_first: np.ndarray
    obs_c2: np.ndarray
    obs_B: np.ndarray
    theta: np.ndarray
    theta_cal: np.ndarray
    theta_m: np.ndarray
    p_tri: tuple
    p_m: tuple
    p_cal: tuple
    draws: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)

    def index(self, kappa) -> int:
        """The position of ``kappa`` in ``kappas``."""
        return _kappa_index(self.kappas, kappa)


def _null_tri(obs_null, kappas: Sequence, factor: float) -> dict:
    """Tri of the observed N3b graphs at each inner kappa, from the results of :func:`graph_tests` (or arrays)."""
    out = {}
    for kappa in kappas:
        if obs_null is None or kappa not in obs_null:
            raise ValueError(f"theta^cal at kappa = {kappa} needs the N3b graphs of the observed network (obs_null)")
        item = obs_null[kappa]
        if getattr(item, "null", "n3b") != "n3b":
            raise ValueError("obs_null holds the N3b graphs of the observed network")
        if float(getattr(item, "factor", factor)) != float(factor):
            raise ValueError(f"the observed N3b graphs at kappa = {kappa} have the length {item.factor}, the "
                             f"inner graphs {factor}: pass the length in force as factor")
        out[kappa] = np.asarray(getattr(item, "tri", item))
    return out


def _n4_result(score: str, k: int, ranks: str, factor: float, net: Observed, kappas_inner: Sequence, model,
               reps: Sequence[n4.Rep], obs_tri: Mapping, draws: list, timings: dict) -> N4Result:
    """Estimates and Monte Carlo tests of a data-level null from its replicates (``motifs.estimands`` E2-E4)."""
    nk = len(net.kappas)
    tri_obs = np.array([s.tri for s in net.stats], dtype=np.int64)
    m_obs = np.array([s.m for s in net.stats], dtype=np.int64)
    tri = np.array([r.tri for r in reps], dtype=np.int64).reshape(len(reps), nk)
    m = np.array([r.m for r in reps], dtype=np.int64).reshape(len(reps), nk)
    null_mean = np.array([r.null_mean for r in reps], dtype=np.float64).reshape(len(reps), nk)
    null_c2 = np.array([r.null_c2 for r in reps], dtype=np.float64).reshape(len(reps), nk)
    obs_mean, obs_first, obs_c2 = np.full(nk, np.nan), np.full(nk, np.nan), np.full(nk, np.nan)
    obs_B = np.zeros(nk, dtype=np.int64)
    theta_cal = np.full(nk, np.nan)
    p_cal = [PValues(math.nan, math.nan, math.nan)] * nk
    for kappa in kappas_inner:
        i = net.index(kappa)
        g = obs_tri[kappa]
        obs_mean[i], obs_c2[i] = _mean_c2(g)
        obs_first[i] = float(np.mean(g[:n4.B_DEG])) if len(g) else math.nan
        obs_B[i] = len(g)
        theta_cal[i] = n4.theta_cal(tri_obs[i], obs_mean[i], tri[:, i], null_mean[:, i])
        with np.errstate(divide="ignore", invalid="ignore"):
            p_cal[i] = _mc(np.float64(tri_obs[i]) / obs_first[i], tri[:, i] / null_mean[:, i])
    return N4Result(
        score=score, k=int(k), B=len(reps), ranks=ranks, factor=float(factor), kappas=net.kappas, Ks=net.Ks,
        kappas_inner=tuple(kappas_inner), model=model, tri_obs=tri_obs, m_obs=m_obs, tri=tri, m=m,
        null_mean=null_mean, null_c2=null_c2, n_const=np.array([r.n_const for r in reps], dtype=np.int64),
        obs_mean=obs_mean, obs_mean_first=obs_first, obs_c2=obs_c2, obs_B=obs_B,
        theta=np.atleast_1d(n4.theta(tri_obs, tri)), theta_cal=theta_cal,
        theta_m=np.atleast_1d(n4.theta_m(m_obs, m)),
        p_tri=tuple(_mc(tri_obs[i], tri[:, i]) for i in range(nk)),
        p_m=tuple(_mc(m_obs[i], m[:, i]) for i in range(nk)), p_cal=tuple(p_cal), draws=draws, timings=timings)


def n4_block(X: np.ndarray, obs: Observed, k: int, streams, B: int = B_N4, kappas_inner: Sequence = (),
             ranks: str = "pit", factor: float = 100, lat: copula.Latent | None = None,
             obs_null: Mapping | None = None, keep: int = 0) -> N4Result:
    """N4_k on the dataset ``X`` with the observed S1 networks ``obs`` (``motifs.n4``, ``motifs.estimands``).

    The fit at ``k`` factors (``k = 0``: independent margins) on the latent correlation ``lat`` (computed from
    ``X`` and the kept midranks when not given; pass one :func:`latent` to the fits at several k).  ``B``
    replicates: replicate b is the draw of the label ``streams.n4(k, b)``, ranked by ``ranks`` ('pit', or 'exact'
    where the PIT pilot of the dataset's cell failed), with Tri and M at every kappa of ``obs`` and, at the
    budgets ``kappas_inner``, 20 inner N3b graphs on the labels ``streams.n4cal(k, b, j, kappa)`` at ``factor`` x
    |E| attempts, the length in force for the N3b graphs of the dataset.

    ``obs_null``: a dict kappa -> the N3b result of :func:`graph_tests` for the observed network (or its Tri
    array), needed at every inner kappa: theta^cal takes the mean of all its graphs, the calibrated Monte Carlo
    test the mean of its first 20.  ``keep``: the number of first draws ``(F, E)`` kept in the result for the
    jackknife (a draw is n x (p + k) float32).
    """
    clock = _Clock()
    kappas_inner = tuple(kappas_inner)
    obs_tri = _null_tri(obs_null, kappas_inner, factor)
    if lat is None:
        lat = latent(X, obs.ranks)
    clock.lap("latent")
    model = n4.fit(None, k, lat=lat)
    clock.lap("fit")
    reps, draws = [], []
    for b in range(int(B)):
        F, E = n4.draw(streams.n4(k, b), obs.n, k, obs.p)
        clock.lap("draws")
        reps.append(n4.replicate(model, F, E, obs.n_tf, obs.keys, obs.Ks, None, ranks,
                                 n4.inner_labels(streams, k, b, kappas_inner, obs.n_tf), factor))
        clock.lap("replicates")
        if b < keep:
            draws.append((F, E))
    return _n4_result(obs.score, k, ranks, factor, obs, kappas_inner, model, reps, obs_tri, draws, clock.t)


# ----------------------------------------------------------------------------
# Block 4: the donor jackknife of S1
# ----------------------------------------------------------------------------


class Entry(NamedTuple):
    """The jackknife interval of one statistic at one k and kappa (``motifs.jackknife``, ``motifs.labels``).

    ``interval``: the ``jackknife.Interval`` (estimate, lower, upper, se, df, V, V_J, V_MC, V_MC_g, v, flag_mc,
    lower_d1, upper_d1, mc_full, mc_g_full, D, B_fold).  ``label``: the label of (lower, upper) at df =
    floor(D_Kish) - 1; ``label_d1``: the label of the interval at df = D - 1; 'not finite' for a non-finite
    interval.  ``theta_fold`` ``(D,)``: the fold estimates; ``y_fold`` ``(B_fold, D)``: the null terms of the fold
    replicates.  ``v`` = B_fold V_MC.  ``flag_mc``: V_MC + V_MC^g > V_J / 2.  ``flag_budget``: the condition of
    'MC budget not met', sqrt(V_MC) > delta / 4.
    """
    interval: jackknife.Interval
    label: str
    label_d1: str
    theta_fold: np.ndarray
    y_fold: np.ndarray
    v: float
    flag_mc: bool
    flag_budget: bool


@dataclass
class JackknifeResult:
    """The leave-one-donor-out jackknife of one score.

    ``score``, ``ks`` (the k values), ``kappas``.  ``donors`` ``(D,)``: the donor codes in fold order
    (increasing); ``counts``: their cells; ``D``; ``d_kish`` and ``df`` = floor(D_Kish) - 1.  ``B_fold``,
    ``B_graph`` (N3b graphs per fold network, as given: one number or a dict kappa -> number), ``factor`` (their
    length and that of the inner graphs), ``ranks``.
    ``entries``: a dict (k, statistic, kappa) -> :class:`Entry`, statistic 'theta' or 'theta_cal' ('theta_cal'
    only at the kappas where the N4 result of that k has inner graphs).  Fold networks, ``(D, n_kappa)`` in the
    order of ``kappas``: ``tri_fold``, ``m_fold`` (Tri and M of the fold's observed network), ``null_mean_fold``
    and ``c2_fold`` (E_N3b[Tri | G_obs,-d] and c_d^2; NaN at a kappa without theta^cal); ``n_const_fold``
    ``(D,)``.  Fold replicates, dicts k -> float ``(B_fold, D, n_kappa)``: ``rep_tri``, ``rep_m``,
    ``rep_null_mean`` (NaN for a fold whose fit failed).  ``fits``: a dict k -> the record of the fold fits, one
    int array ``(D,)`` per name of ``FIT_FIELDS`` (-1 where the fit failed) and ``error`` (a list, the message
    of a failed fit or None).  ``z_folds``: a dict k -> ``(D, n_tests)``, the closure z values of each fold fit
    (only with ``tests``).  ``timings``: seconds per section, summed over the folds.
    """
    score: str
    ks: tuple
    kappas: tuple
    donors: np.ndarray
    counts: np.ndarray
    D: int
    d_kish: float
    df: int
    B_fold: int
    B_graph: object
    factor: float
    ranks: str
    entries: dict
    tri_fold: np.ndarray
    m_fold: np.ndarray
    null_mean_fold: np.ndarray
    c2_fold: np.ndarray
    n_const_fold: np.ndarray
    rep_tri: dict
    rep_m: dict
    rep_null_mean: dict
    fits: dict
    z_folds: dict
    timings: dict


def fold_codes(donor: np.ndarray) -> np.ndarray:
    """The donor (or group) codes of the folds, in increasing order: fold -d is the cells with another code."""
    codes = np.unique(np.asarray(donor))
    if codes.size < 2:
        raise ValueError("a jackknife needs at least 2 donors")
    return codes


def _fit_table(D: int) -> dict:
    return {**{name: np.full(D, -1, dtype=np.int64) for name in FIT_FIELDS}, "error": [None] * D}


def _record_fit(table: dict, i: int, info: Mapping) -> None:
    for name in FIT_FIELDS:
        table[name][i] = int(info[name])


def _draw(res: N4Result, streams, b: int, n: int, p: int) -> tuple[np.ndarray, np.ndarray]:
    """The draw (F_b, E_b) of replicate b of the N4 result: the kept one, or the same values drawn again."""
    if b < len(res.draws):
        return res.draws[b]
    return n4.draw(streams.n4(res.k, b), n, res.k, p)


def _entry(iv: jackknife.Interval, theta_fold: np.ndarray, y_fold: np.ndarray) -> Entry:
    return Entry(iv, labels.label(iv.lower, iv.upper), labels.label(iv.lower_d1, iv.upper_d1),
                 np.asarray(theta_fold, dtype=np.float64), np.asarray(y_fold, dtype=np.float64), float(iv.v),
                 bool(iv.flag_mc), labels.mc_budget_not_met(iv.V_MC))


def _intervals(res: N4Result, kappas: Sequence, cal: Sequence, tri_fold: np.ndarray, mean_fold: np.ndarray,
               c2_fold: np.ndarray, rep_tri: np.ndarray, rep_mean: np.ndarray, df: int, B_graph) -> dict:
    """The entries of one k: the intervals of theta at every kappa of ``kappas`` and of theta^cal at those of
    ``cal``, from the fold networks ``(D, n_kappa)`` and the fold replicates ``(B_fold, D, n_kappa)``; the
    full-data terms come from the replicates and the observed N3b graphs of ``res``."""
    out = {}
    for j, kappa in enumerate(kappas):
        i = res.index(kappa)
        t_rep = rep_tri[:, :, j]
        theta_fold = n4.theta(tri_fold[:, j], t_rep)
        y_fold = jackknife.y_theta(t_rep)
        iv = jackknife.interval(res.theta[i], theta_fold, y_fold, jackknife.y_theta(res.tri[:, i]), df, res.B)
        out[(res.k, "theta", kappa)] = _entry(iv, theta_fold, y_fold)
        if not _has_kappa(cal, kappa):
            continue
        mu_rep = rep_mean[:, :, j]
        theta_fold = n4.theta_cal(tri_fold[:, j], mean_fold[:, j], t_rep, mu_rep)
        y_fold = jackknife.y_theta_cal(t_rep, mu_rep)
        iv = jackknife.interval(res.theta_cal[i], theta_fold, y_fold,
                                jackknife.y_theta_cal(res.tri[:, i], res.null_mean[:, i]), df, res.B,
                                graph=(c2_fold[:, j], _per_kappa(B_graph, kappa), res.obs_c2[i], res.obs_B[i]))
        out[(res.k, "theta_cal", kappa)] = _entry(iv, theta_fold, y_fold)
    return out


def _per_kappa(value, kappa) -> int:
    """A number of graphs given as one int or as a dict kappa -> int."""
    if isinstance(value, Mapping):
        for key, number in value.items():
            if float(key) == float(kappa):
                return int(number)
        raise KeyError(f"no number of graphs for kappa = {kappa!r}")
    return int(value)


def _settings(results: Mapping, ranks, factor) -> tuple[str, float]:
    """The ranking method and the inner chain length of the fold replicates: those of the full-data results."""
    found_ranks = {res.ranks for res in results.values()}
    found_factor = {float(res.factor) for res in results.values()}
    if ranks is not None:
        found_ranks.add(ranks)
    if factor is not None:
        found_factor.add(float(factor))
    if len(found_ranks) != 1 or len(found_factor) != 1:
        raise ValueError("the folds use the ranking method and the chain length of the full-data replicates: "
                         f"found ranks {sorted(found_ranks)} and lengths {sorted(found_factor)}")
    return found_ranks.pop(), found_factor.pop()


def jackknife_block(X: np.ndarray, donor: np.ndarray, obs: Observed, n4_results, streams,
                    kappas: Sequence | None = None, B_fold: int = B_FOLD, B_graph=B_GRAPH,
                    ranks: str | None = None, factor: float | None = None,
                    tests: closure.Tests | None = None) -> JackknifeResult:
    """The leave-one-donor-out jackknife of ``motifs.jackknife`` for S1, at every k of ``n4_results`` (one
    :class:`N4Result` of :func:`n4_block` or a dict k -> result) and every kappa of ``kappas`` (default: those of
    ``obs``), from one pass over the folds.

    Fold -d is the cells whose ``donor`` code is not d, the folds in increasing order of the code; d is also the
    fold number of the stream labels (0 to 99).  Each fold computes once, for all k: S1 on its cells (fold
    midranks, its own constant genes), the graphs with the same K, Tri_obs, and at the kappas with theta^cal
    E_N3b[Tri | G_obs,-d] and c_d^2 over ``B_graph`` graphs (one number, or a dict kappa -> number) on the labels
    ``streams.graph_null("s1", kappa, "n3b", g, fold=d)``; the latent correlation of its cells.  Then, per k:
    the N4 fit started from the full-data Psi with the loadings rotated onto the full-data loadings, and
    ``B_fold`` replicates that read the rows of the fold's cells of the full-data draws b < ``B_fold`` (the kept
    draws of the result, else drawn again on their label) with the inner-graph labels of the full data.  With
    ``tests`` (``closure.Tests``) the z values of the closure test of each fold fit are returned, and no fold
    model is kept.

    ``ranks`` and ``factor`` (the length of the fold N3b graphs and of the inner graphs) default to those of the
    full-data results and must agree with them.  The intervals take df = floor(D_Kish) - 1 of the donor cell
    counts; the graph-null terms of theta^cal come from the fold graphs and from the observed N3b graphs that the
    N4 block was given.  A fold fit that raises a numerical error leaves NaN fold values (``fits[k]["error"]``).
    """
    clock = _Clock()
    results = {n4_results.k: n4_results} if isinstance(n4_results, N4Result) else dict(n4_results)
    if not results:
        raise ValueError("no N4 result")
    ranks, factor = _settings(results, ranks, factor)
    if any(res.B < B_fold for res in results.values()):
        raise ValueError("the fold draws are the first B_fold draws of the full data: B_fold exceeds B")
    X = np.asarray(X)
    donor = np.asarray(donor)
    n, p, n_tf = obs.n, obs.p, obs.n_tf
    if X.shape != (n, p) or donor.shape != (n,):
        raise ValueError("X and donor do not fit the observed network")
    kappas = tuple(obs.kappas if kappas is None else kappas)
    Ks = [obs.K(kappa) for kappa in kappas]
    cal = {k: tuple(kappa for kappa in kappas if _has_kappa(res.kappas_inner, kappa)) for k, res in results.items()}
    cal_any = tuple(kappa for kappa in kappas if any(_has_kappa(c, kappa) for c in cal.values()))
    codes = fold_codes(donor)
    counts = np.array([np.count_nonzero(donor == d) for d in codes], dtype=np.int64)
    D, nk = codes.size, len(kappas)
    tri_fold, m_fold = np.full((D, nk), np.nan), np.full((D, nk), np.nan)
    mean_fold, c2_fold = np.full((D, nk), np.nan), np.full((D, nk), np.nan)
    n_const_fold = np.zeros(D, dtype=np.int64)
    rep_tri = {k: np.full((B_fold, D, nk), np.nan) for k in results}
    rep_m = {k: np.full((B_fold, D, nk), np.nan) for k in results}
    rep_mean = {k: np.full((B_fold, D, nk), np.nan) for k in results}
    fits = {k: _fit_table(D) for k in results}
    z_folds = {} if tests is None else {k: np.full((D, len(tests.tri)), np.nan) for k in results}
    clock.lap("setup")
    for i, d in enumerate(codes):
        rows = np.flatnonzero(donor != d)
        Xd = X[rows]
        excluded = graph.constant_genes(Xd)
        n_const_fold[i] = np.count_nonzero(excluded)
        R = scores.midranks(Xd)
        edges = graph.top_edges(n4.s1_values(R, excluded, n_tf), obs.keys, max(Ks), excluded)
        clock.lap("fold_network")
        for j, (kappa, K) in enumerate(zip(kappas, Ks)):
            st = graph.stats(edges[:K], n_tf, p)
            tri_fold[i, j], m_fold[i, j] = st.tri, st.m
            if _has_kappa(cal_any, kappa):
                names = graph_labels(streams, "s1", kappa, "n3b", _per_kappa(B_graph, kappa), fold=int(d))
                mean_fold[i, j], c2_fold[i, j] = swaps.null_mean(edges[:K], n_tf, p, names, factor)
        clock.lap("fold_graph_null")
        lat = latent(Xd, R)
        clock.lap("fold_latent")
        for k, res in results.items():
            try:
                model = n4.fit(None, k, psi0=res.model.psi, lat=lat, rotate_to=res.model.lam)
            except FIT_FAILURES as err:
                fits[k]["error"][i] = f"{type(err).__name__}: {err}"
                clock.lap("fold_fit")
                continue
            _record_fit(fits[k], i, model.info)
            if tests is not None:
                z_folds[k][i] = closure.z_values(model.rho, model.lam, model.psi, tests)
            clock.lap("fold_fit")
            for b in range(B_fold):
                F, E = _draw(res, streams, b, n, p)
                clock.lap("fold_draws")
                rep = n4.replicate(model, F, E, n_tf, obs.keys, Ks, rows, ranks,
                                   n4.inner_labels(streams, k, b, cal[k], n_tf), factor)
                rep_tri[k][b, i], rep_m[k][b, i], rep_mean[k][b, i] = rep.tri, rep.m, rep.null_mean
                clock.lap("fold_replicates")
    df = jackknife.df_kish(counts)
    entries = {}
    for k, res in results.items():
        entries.update(_intervals(res, kappas, cal[k], tri_fold, mean_fold, c2_fold, rep_tri[k], rep_mean[k], df,
                                  B_graph))
    clock.lap("intervals")
    return JackknifeResult(
        score="s1", ks=tuple(results), kappas=kappas, donors=codes, counts=counts, D=D,
        d_kish=float(jackknife.kish(counts)), df=df, B_fold=int(B_fold), B_graph=B_graph, factor=factor,
        ranks=ranks, entries=entries, tri_fold=tri_fold, m_fold=m_fold, null_mean_fold=mean_fold, c2_fold=c2_fold,
        n_const_fold=n_const_fold, rep_tri=rep_tri, rep_m=rep_m, rep_null_mean=rep_mean, fits=fits,
        z_folds=z_folds, timings=clock.t)


# ----------------------------------------------------------------------------
# Block 5: S2 with N4^W
# ----------------------------------------------------------------------------


@dataclass
class S2Result:
    """The analysis of score S2 with N4^W_k at one kappa.

    ``net``: the observed S2 network (:class:`Observed`, score 's2').  ``W_min``, ``n_below`` (pairs of C with
    W_ab < W_min), ``n_blocks`` (blocks with at least 10 cells), ``n_ineligible`` (genes eligible in no block).
    ``null``: the N3b test of the S2 network (:class:`NullResult`; ``null.factor`` is the length used for every
    N3b graph of the block).  ``n4``: the N4^W replicates and estimates (:class:`N4Result`, score 's2', one kappa;
    its ``model`` has no matrices).  ``jackknife``: the donor jackknife (:class:`JackknifeResult`, score 's2',
    entries (k, 'theta', kappa) and (k, 'theta_cal', kappa)).  ``timings``: seconds per section.
    """
    net: Observed
    W_min: float
    n_below: int
    n_blocks: int
    n_ineligible: int
    null: NullResult
    n4: N4Result
    jackknife: JackknifeResult
    timings: dict


def _check_nested(block: np.ndarray, donor: np.ndarray) -> None:
    """Every block lies within one donor (the folds of S2 drop whole blocks)."""
    in_block = block >= 0
    pairs = np.unique(np.stack((block[in_block], donor[in_block]), axis=1), axis=0)
    if len(pairs) != np.unique(block[in_block]).size:
        raise ValueError("a block holds cells of more than one donor")


def _drop(model: n4w.ModelW, own: np.ndarray, k: int) -> n4w.ModelW:
    """The fold fit ``n4w.drop(model, own, k)`` without the blocks ``own`` of a donor, with exact zeros for a gene
    whose eligible blocks all leave with the donor.

    Such a gene has no padded score in the fold: its sums of cross-products are 0.  The subtraction of the donor's
    cross-products from the full-data sums leaves rounding noise of either sign in their place, and noise above 0
    would be read as a gene with variance.  Its padded scores and sums are therefore set to 0 before the
    subtraction, which changes no entry of another gene; the fold fit then treats the gene as a direct fit on the
    fold's cells does (zero correlations, a unit diagonal, counted as a gene without variance).
    """
    out = np.isin(model.ids, own)
    lost = model.elig[out].any(axis=0) & ~model.elig[~out].any(axis=0)
    if lost.any():
        W, C = model.W.copy(), model.C.copy()
        W[:, lost] = 0.0
        C[lost, :] = 0.0
        C[:, lost] = 0.0
        model = model._replace(W=W, C=C)
    return n4w.drop(model, own, k)


def s2_block(X: np.ndarray, donor: np.ndarray, block: np.ndarray, n_tf: int, keys: np.ndarray, k: int, streams,
             B: int = B_N4, B_fold: int = B_FOLD, B_graph: int = B_GRAPH, factor_n3b: float | None = None,
             kappa=graph.KAPPA_PRIMARY, draws: Sequence | None = None) -> S2Result:
    """Score S2 with N4^W_k at ``kappa``: network, N3b test, replicates, estimates and the donor jackknife
    (``motifs.scores``, ``motifs.n4`` (9), ``motifs.jackknife``).

    ``block`` gives the block of each cell (a negative value = no block; blocks with fewer than 10 cells are not
    used); every block must lie within one donor.  The S2 network takes the tie keys ``keys`` and the constant
    genes of ``X``.  Its N3b graphs (``B_graph``, score token 's2') run the mixing rule unless ``factor_n3b``
    gives their length; the length in force then holds for the fold graphs and for every inner graph.  The ``B``
    replicates read the draws of the labels ``streams.n4(k, b)``, those of the S1 replicates (``draws``: draws
    that the S1 block kept at the same k, used instead of drawing them again), and their inner graphs the labels
    ``streams.n4cal(k, b, j, kappa)``.

    Every donor is a fold, also one without a block of 10 cells.  Fold -d: S2 of the fold's cells (its own
    eligibility, weights and W floor), the graph with the same K, ``B_graph`` N3b graphs on the labels
    ``streams.graph_null("s2", kappa, "n3b", g, fold=d)``, the fit ``n4w.drop`` without the donor's blocks
    (started from the full-data Psi, loadings rotated; a gene that is eligible only in the donor's blocks gets
    exact zeros, :func:`_drop`) and ``B_fold`` replicates on the fold's rows of the same draws.  A donor that
    holds every block, or a fold fit that raises a numerical error, leaves NaN fold values.
    """
    clock = _Clock()
    X, donor, block = np.asarray(X), np.asarray(donor), np.asarray(block)
    n, p = X.shape
    n_tf = int(n_tf)
    if donor.shape != (n,) or block.shape != (n,):
        raise ValueError("donor and block need one value per cell")
    if B < B_fold:
        raise ValueError("the fold draws are the first B_fold draws of the full data: B_fold exceeds B")
    _check_nested(block, donor)
    codes = fold_codes(donor)
    full = scores.s2(X, block, n_tf)
    net = network(full.S, n_tf, keys, (kappa,), graph.constant_genes(X), "s2", n)
    K = net.Ks[0]
    clock.lap("score")
    null = graph_tests(net, streams, kappa, ("n3b",), B_graph, mix=factor_n3b is None, factor=factor_n3b)["n3b"]
    factor = null.factor
    clock.lap("graph_null")
    model = n4w.fit(X, block, k)
    clock.lap("fit")
    kept = list(draws or [])
    reps, fold_draws = [], []
    for b in range(int(B)):
        F, E = kept[b] if b < len(kept) else n4.draw(streams.n4(k, b), n, k, p)
        clock.lap("draws")
        reps.append(n4w.replicate(model, F, E, n_tf, keys, [K], full,
                                  inner=n4.inner_labels(streams, k, b, (kappa,), n_tf), factor=factor))
        clock.lap("replicates")
        if b < B_fold:
            fold_draws.append((F, E))
    slim = model._replace(rho=None, W=None, C=None)
    res = _n4_result("s2", k, "exact", factor, net, (kappa,), slim, reps, {kappa: null.tri}, [], {})

    counts = np.array([np.count_nonzero(donor == d) for d in codes], dtype=np.int64)
    D = codes.size
    tri_fold, m_fold = np.full((D, 1), np.nan), np.full((D, 1), np.nan)
    mean_fold, c2_fold = np.full((D, 1), np.nan), np.full((D, 1), np.nan)
    n_const_fold = np.zeros(D, dtype=np.int64)
    rep_tri, rep_m, rep_mean = (np.full((B_fold, D, 1), np.nan) for _ in range(3))
    fits = _fit_table(D)
    for i, d in enumerate(codes):
        rows = np.flatnonzero(donor != d)
        Xd = X[rows]
        fold = scores.s2(Xd, block[rows], n_tf)
        excluded = graph.constant_genes(Xd)
        n_const_fold[i] = np.count_nonzero(excluded)
        edges = graph.top_edges(fold.S, keys, K, excluded)
        st = graph.stats(edges, n_tf, p)
        tri_fold[i, 0], m_fold[i, 0] = st.tri, st.m
        clock.lap("fold_network")
        names = graph_labels(streams, "s2", kappa, "n3b", B_graph, fold=int(d))
        mean_fold[i, 0], c2_fold[i, 0] = swaps.null_mean(edges, n_tf, p, names, factor)
        clock.lap("fold_graph_null")
        own = np.unique(block[donor == d])
        if np.isin(model.ids, own).all():
            fits["error"][i] = "no block is left without this donor"
            continue
        try:
            model_d = _drop(model, own, k)
        except FIT_FAILURES as err:
            fits["error"][i] = f"{type(err).__name__}: {err}"
            clock.lap("fold_fit")
            continue
        _record_fit(fits, i, model_d.info)
        clock.lap("fold_fit")
        for b, (F, E) in enumerate(fold_draws):
            rep = n4w.replicate(model_d, F, E, n_tf, keys, [K], fold,
                                inner=n4.inner_labels(streams, k, b, (kappa,), n_tf), factor=factor)
            rep_tri[b, i], rep_m[b, i], rep_mean[b, i] = rep.tri, rep.m, rep.null_mean
        clock.lap("fold_replicates")
    df = jackknife.df_kish(counts)
    entries = _intervals(res, (kappa,), (kappa,), tri_fold, mean_fold, c2_fold, rep_tri, rep_mean, df, B_graph)
    clock.lap("intervals")
    jk = JackknifeResult(
        score="s2", ks=(int(k),), kappas=(kappa,), donors=codes, counts=counts, D=D,
        d_kish=float(jackknife.kish(counts)), df=df, B_fold=int(B_fold), B_graph=int(B_graph), factor=factor,
        ranks="exact", entries=entries, tri_fold=tri_fold, m_fold=m_fold, null_mean_fold=mean_fold,
        c2_fold=c2_fold, n_const_fold=n_const_fold, rep_tri={int(k): rep_tri}, rep_m={int(k): rep_m},
        rep_null_mean={int(k): rep_mean}, fits={int(k): fits}, z_folds={}, timings={})
    return S2Result(net, float(full.W_min), int(full.n_below), int(full.n_b.size),
                    int(model.info["n_ineligible"]), null, res, jk, clock.t)


# ----------------------------------------------------------------------------
# Block 6: the closure test
# ----------------------------------------------------------------------------


class FoldZ(NamedTuple):
    """The closure z values of the fits without one group each: ``z`` ``(G, n_tests)`` (a row of NaN for a fit
    that failed), ``groups`` ``(G,)`` the group codes in fold order, ``fits`` the record of the fold fits (as
    ``JackknifeResult.fits[k]``) and ``seconds``."""
    z: np.ndarray
    groups: np.ndarray
    fits: dict
    seconds: float


@dataclass
class ClosureResult:
    """The factor-adjusted triangle-closure test of one network (``motifs.closure_test``).

    ``kappa``, ``k`` (factors of the fit), ``n`` (cells, for the Fisher-z reference), ``df`` and ``D`` (folds;
    None and 0 without fold values).  ``triangles`` int32 ``(n_tri, 3)`` rows u < v < w; ``tests``
    (``closure.Tests``: tri, u, v, w, given_w, one entry per test); ``z`` ``(n_tests,)`` of the full-data fit.
    With fold values: ``result`` (``closure.Result``: t, p, se per test; a failed test has t and p NaN),
    ``n_failed_tests``, and per triangle ``p_max``, ``ffl`` (FFL-compatible: p_max <= 0.05), ``failed`` (no call);
    ``shares`` (``closure.Shares``: share, n_ffl, n_tri, n_failed over all, two-TF and three-TF triangles; E9).
    The Fisher-z reference, always: ``fisher`` (``closure.Result`` with SE 1 / sqrt(n - k - 3 - m)) and its calls
    ``fisher_p_max``, ``fisher_ffl``, ``fisher_failed``, ``fisher_shares``.  ``seconds``: wall time.
    """
    kappa: float
    k: int
    n: int
    df: float | None
    D: int
    triangles: np.ndarray
    tests: closure.Tests
    z: np.ndarray
    result: closure.Result | None
    n_failed_tests: int
    p_max: np.ndarray | None
    ffl: np.ndarray | None
    failed: np.ndarray | None
    shares: closure.Shares | None
    fisher: closure.Result
    fisher_p_max: np.ndarray
    fisher_ffl: np.ndarray
    fisher_failed: np.ndarray
    fisher_shares: closure.Shares
    seconds: float


def closure_tests(obs: Observed, kappa=graph.KAPPA_PRIMARY) -> tuple[np.ndarray, closure.Tests]:
    """``(triangles, tests)`` of the network of ``obs`` at ``kappa``: the triangle list and the tests of every
    triangle (5 for a two-TF, 6 for a three-TF triangle)."""
    triangles = graph.triangles(obs.edges_at(kappa), obs.n_tf, obs.p)
    return triangles, closure.tests(triangles, obs.n_tf)


def fold_closure(X: np.ndarray, groups: np.ndarray, model: n4.Model, tests: closure.Tests) -> FoldZ:
    """The closure z values of the leave-one-group-out fits, for a dataset without donors: for each code of
    ``groups`` (increasing) the N4 fit at the k of ``model`` on the cells of the other groups, started from the
    full-data Psi with its loadings rotated onto the full-data loadings, and ``closure.z_values`` of that fit."""
    start = time.perf_counter()
    X, groups = np.asarray(X), np.asarray(groups)
    if groups.shape != (X.shape[0],):
        raise ValueError("groups needs one value per cell")
    codes = fold_codes(groups)
    z = np.full((codes.size, len(tests.tri)), np.nan)
    fits = _fit_table(codes.size)
    for i, g in enumerate(codes):
        try:
            fold = n4.fit(None, model.k, psi0=model.psi, lat=latent(X[groups != g]), rotate_to=model.lam)
        except FIT_FAILURES as err:
            fits["error"][i] = f"{type(err).__name__}: {err}"
            continue
        _record_fit(fits, i, fold.info)
        z[i] = closure.z_values(fold.rho, fold.lam, fold.psi, tests)
    return FoldZ(z, codes, fits, time.perf_counter() - start)


def closure_block(model: n4.Model, obs: Observed, kappa=graph.KAPPA_PRIMARY, z_folds: np.ndarray | None = None,
                  df: float | None = None, n: int | None = None) -> ClosureResult:
    """The closure test of the triangles of the S1 network of ``obs`` at ``kappa`` on the fit ``model``.

    Without ``z_folds`` the result holds the triangles, the tests, the full-data z values and the Fisher-z
    reference, so that the caller can pass the tests to the folds (``jackknife_block(..., tests=...)`` or
    :func:`fold_closure`).  With ``z_folds`` ``(D, n_tests)`` and ``df`` (floor(D_Kish) - 1 with donor folds, 9
    with 10 pseudo-donor groups) it adds the jackknife tests, p_max, the calls, the failed counts and the shares.
    ``n`` is the number of cells of the Fisher-z reference (default: those of the fit).  A ``df`` below 1 gives no
    test: every test and triangle then counts as failed.
    """
    start = time.perf_counter()
    triangles, tests = closure_tests(obs, kappa)
    n_tri = len(triangles)
    z = closure.z_values(model.rho, model.lam, model.psi, tests)
    n = int(model.n if n is None else n)
    fisher = closure.fisher_reference(z, n, model.k, tests.given_w)
    f_max, f_ffl, f_failed = closure.calls(tests, fisher.p, n_tri)
    result = p_max = ffl = failed = shares = None
    n_failed_tests, D = 0, 0
    if z_folds is not None:
        z_folds = np.asarray(z_folds, dtype=np.float64)
        if z_folds.ndim != 2 or z_folds.shape[1] != z.size or df is None:
            raise ValueError("z_folds must be (D, n_tests) for the tests of this network, with df")
        D = z_folds.shape[0]
        if df >= 1:
            result = closure.evaluate(z, z_folds, df)
        else:
            nan = np.full(z.shape, np.nan)
            result = closure.Result(nan, nan.copy(), closure.jackknife_se(z_folds))
        n_failed_tests = int(np.count_nonzero(result.failed))
        p_max, ffl, failed = closure.calls(tests, result.p, n_tri)
        shares = closure.shares(ffl, triangles, obs.n_tf, failed)
    return ClosureResult(kappa, int(model.k), n, df, D, triangles, tests, z, result, n_failed_tests, p_max, ffl,
                         failed, shares, fisher, f_max, f_ffl, f_failed,
                         closure.shares(f_ffl, triangles, obs.n_tf, f_failed), time.perf_counter() - start)


# ----------------------------------------------------------------------------
# Block 7: N4+R
# ----------------------------------------------------------------------------


@dataclass
class N4RResult:
    """N4_k+R (or N4+R_noTT with ``nott``) at kappa = 10 on one dataset (``motifs.n4_plus_r``).

    ``plan``: the ``n4r.Plan`` of the replicates (edges, arcs, k_tt, order, pool, c, evaluations, pilot_taus,
    target, out_deg, nott); for the variant without TF -> TF arcs it carries the c and the pool of the N4+R plan.
    ``k``, ``kappa``, ``K``, ``B``, ``ranks``.  ``tri_obs``, ``m_obs``: the observed S1 statistics.  Replicates
    ``(B,)``: ``tri``, ``m``, ``n_const``, ``n_floor`` (genes whose incoming weights were scaled to the variance
    floor), ``n_scaled``, ``accept`` (the accepted share of the swap attempts; NaN for the variant), ``n_arcs``,
    ``n_tt``.  ``theta_plus_r`` (E8), ``p_tri`` and ``p_m`` (the Monte Carlo tests of Tri and M against the
    replicates).  The calibration record: ``c``, ``evaluations`` (pairs (c, median pilot threshold) in the order
    evaluated), ``pilot_taus`` (the 3 pilot thresholds at each), ``target`` (the observed tau^U_K); for the
    variant those of the N4+R plan it was given.  ``mean_floor``: the mean of ``n_floor``.  ``timings``.
    """
    plan: n4r.Plan
    nott: bool
    k: int
    kappa: float
    K: int
    B: int
    ranks: str
    tri_obs: int
    m_obs: int
    tri: np.ndarray
    m: np.ndarray
    n_const: np.ndarray
    n_floor: np.ndarray
    n_scaled: np.ndarray
    accept: np.ndarray
    n_arcs: np.ndarray
    n_tt: np.ndarray
    theta_plus_r: float
    p_tri: PValues
    p_m: PValues
    c: float
    evaluations: tuple
    pilot_taus: tuple
    target: float
    mean_floor: float
    timings: dict


def n4r_block(model: n4.Model, obs: Observed, streams, keys: np.ndarray | None = None, B: int = B_N4,
              ranks: str = "pit", nott: bool = False, plan: n4r.Plan | None = None) -> N4RResult:
    """N4+R at the k of ``model`` on the observed S1 network ``obs`` at kappa = 10: the plan (``n4r.prepare``:
    residual graph of the factor-adjusted score with the constant genes of ``obs`` unranked, orientation, weight
    pool, calibrated c; or the ``plan`` given), ``B`` replicates, theta^+R and the Monte Carlo test of Tri.

    With ``nott`` the variant N4+R_noTT runs: ``plan`` is the N4+R plan of the same dataset (prepared here when
    not given), whose c and pool it takes; its graphs take the TF out-degrees of the observed network.  ``keys``
    defaults to the tie keys of ``obs``.
    """
    clock = _Clock()
    keys = obs.keys if keys is None else keys
    kappa = n4r.KAPPA
    K, st = obs.K(kappa), obs.stat(kappa)
    if plan is None:
        plan = n4r.prepare(model, obs.n_tf, K, streams, keys, obs.excluded)
    base = plan
    if nott:
        if plan.nott:
            raise ValueError("N4+R_noTT takes the plan of N4+R on the same dataset")
        plan = n4r.prepare_nott(model, obs.edges_at(kappa), obs.n_tf, streams, base.c, base.pool)
    elif plan.nott:
        raise ValueError("the plan given is one of N4+R_noTT")
    clock.lap("prepare")
    reps, infos = [], []
    for b in range(int(B)):
        rep, info = n4r.replicate_info(plan, model, b, obs.n_tf, keys, [K], streams, ranks, nott=nott)
        reps.append(rep)
        infos.append(info)
    clock.lap("replicates")
    tri = np.array([r.tri[0] for r in reps], dtype=np.int64)
    m = np.array([r.m[0] for r in reps], dtype=np.int64)
    n_floor = np.array([i.n_floor for i in infos], dtype=np.int64)
    return N4RResult(
        plan=plan, nott=bool(nott), k=int(model.k), kappa=kappa, K=K, B=len(reps), ranks=ranks, tri_obs=int(st.tri),
        m_obs=int(st.m), tri=tri, m=m, n_const=np.array([r.n_const for r in reps], dtype=np.int64),
        n_floor=n_floor, n_scaled=np.array([i.n_scaled for i in infos], dtype=np.int64),
        accept=np.array([i.accept for i in infos], dtype=np.float64),
        n_arcs=np.array([i.n_arcs for i in infos], dtype=np.int64),
        n_tt=np.array([i.n_tt for i in infos], dtype=np.int64),
        theta_plus_r=float(n4r.theta_plus_r(st.tri, tri)), p_tri=_mc(st.tri, tri), p_m=_mc(st.m, m),
        c=float(base.c), evaluations=tuple(base.evaluations), pilot_taus=tuple(base.pilot_taus),
        target=float(base.target), mean_floor=float(n_floor.mean()) if len(reps) else math.nan, timings=clock.t)


# ----------------------------------------------------------------------------
# Block 8: score variants under N3b
# ----------------------------------------------------------------------------


class Variant(NamedTuple):
    """A score variant: its network at one kappa (:class:`Observed`) and its N3b test (:class:`NullResult`)."""
    net: Observed
    null: NullResult


def variant_tests(X: np.ndarray, obs: Observed, model: n4.Model, streams, B: int = B_GRAPH,
                  kappa=graph.KAPPA_PRIMARY, factor: float = 100) -> dict[str, Variant]:
    """The two score variants of the simulation under N3b (``motifs.scores``, ``sim.motifs_methods``): a dict
    token -> :class:`Variant`.

    'fadj': the factor-adjusted score |r^U|, the residual latent correlation of the fit ``model`` (at its k).
    'lw': the Ledoit-Wolf partial correlation of the midranks of ``X`` (those kept in ``obs``, else computed).
    Each network takes the budget of ``kappa``, the tie keys and the constant genes of ``obs``; its N3b graphs
    (``B``, labels ``streams.graph_null(token, kappa, "n3b", g)``) make ``factor`` x |E| attempts without the
    mixing rule.
    """
    n_tf, excluded = obs.n_tf, obs.excluded
    S = np.abs(copula.resid_corr(model.rho, model.lam, model.psi)[:n_tf])
    S[:, excluded] = 0.0
    S[excluded[:n_tf], :] = 0.0
    R = scores.midranks(np.asarray(X)) if obs.ranks is None else obs.ranks
    out = {}
    for token, matrix in (("fadj", S), ("lw", scores.lw_partial(R, n_tf, excluded))):
        net = network(matrix, n_tf, obs.keys, (kappa,), excluded, token, obs.n)
        null = graph_tests(net, streams, kappa, ("n3b",), B, mix=False, factor=factor)["n3b"]
        out[token] = Variant(net, null)
    return out


# ----------------------------------------------------------------------------
# Block 9: the number of factors
# ----------------------------------------------------------------------------


class KValues(NamedTuple):
    """``k_hat`` (eigenvalue ratio), ``k_ct`` (states or cell types with at least 1% of the cells), ``k_star`` =
    max(k_hat, k_ct), ``k_member`` = min(2 k*, 50) and the 51 largest ``eigenvalues`` of the latent correlation."""
    k_hat: int
    k_ct: int
    k_star: int
    k_member: int
    eigenvalues: np.ndarray


def k_values(X_or_latent, type_counts) -> KValues:
    """The k of ``motifs.k_choice`` from a dataset ``X`` or its latent correlation (``copula.Latent``, as
    :func:`latent` returns it) and the cells per state or cell type.  ``k_member`` equals ``k_star`` at
    k* = 50; whether the member is then dropped is the caller's rule (``motifs.robustness``)."""
    lat = X_or_latent if isinstance(X_or_latent, copula.Latent) else latent(X_or_latent)
    k_hat, mu = k_choice.eigen_ratio(lat.rho)
    ct = k_choice.k_ct(type_counts)
    star = k_choice.k_star(k_hat, ct)
    return KValues(int(k_hat), int(ct), int(star), k_choice.k_member(star), mu)
