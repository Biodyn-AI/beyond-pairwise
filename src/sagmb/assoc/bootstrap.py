"""The bootstrap of the association component: the draws of a replicate (donors, two donor-half splits, TF and
target weights) and the evaluation of the estimator on blocks of replicates.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``assoc.bootstrap``: each replicate (1) draws J_d donors with replacement; (2) splits the distinct drawn donors
  twice by the rule of ``assoc.splits`` with multiplicities, all copies of a donor in one half; (3) has every
  half-score recomputed with multiplicities (the caller's function ``scores``); (4) draws pigeonhole weights
  (Owen 2007), TF weights w_a ~ Multinomial(n_T; uniform) over the n_T TFs and target weights w_c ~
  Multinomial(n_G; uniform) over the n_G targets, with the edge weight w_e = w_a w_c; (5) computes the RIN
  unweighted over the edges per property and half, the w_e-weighted Pearson, tetrachoric and biserial
  correlations, and the split averages and rhohat*_b of ``assoc.estimator`` over its 2 splits.  A replicate with
  rel*_X <= 0 or rel*_Y <= 0 is left out of the pair's intervals and counted (:func:`exclusions`); the same
  replicates evaluated with w_e = 1 give the donor-only intervals (``unit_weights``); the mean rel* of each
  property (:func:`mean_relstar`).
* ``assoc.splits``, bootstrap replicates: 'the same rule runs on the distinct drawn donors, with N_k multiplied
  by each donor's multiplicity and the closing size counted in draws' (``sagmb.assoc.splits``).
* ``assoc.estimator``: unchanged, through ``estimator.rin`` and ``estimator.evaluate_block``; a 0/1 property is
  1{score > 0} of the half-score (``sim.assoc_methods``, P-latent).
* ``sim.assoc_grid``: one stream per bootstrap replicate gives its donor draw, its splits and its pigeonhole
  weights.  A replicate takes its five draws from ONE generator in this order: the donor draw, the donor order of
  split 1, that of split 2, the TF weights, the target weights (:func:`draw_replicate`).  The generator is then
  handed back, and the caller may draw more from it.  This module builds no stream label: the caller passes one
  generator per replicate.

Not here: the intervals, the p-values and SE^boot (``sagmb.assoc.decision``, on ``PairBlock.z``); the lineage
exclusion of ``assoc.bootstrap`` and every half-score (the application and the simulators).

Two conventions.  The weights of (4) are the counts of as many draws with replacement as the edge set at hand has
units: n_T draws over its n_T TFs and n_G draws over its n_G targets.  The splits of a replicate can leave a half
with few draws and, when every draw falls on one donor, empty: its column of ``V`` is then zero, the caller's
half-scores of that half are not defined (NaN), and the estimator leaves the split out of the replicate's
averages.

Layout of a block of Bb replicates.  Donors, TFs, targets and edges are on axis 0 and the replicates on the last
axis: multiplicities ``(D, Bb)``; halves ``(D, Bb, 2)`` with 1 or 2 for the half of a drawn donor in split 1 and
in split 2, and 0 for a donor that was not drawn; TF weights ``(n_T, Bb)`` and target weights ``(n_G, Bb)``,
integer counts; edge weights ``(n, Bb)``.  The halves of the block are the columns of the weight matrix ``V``
``(D, 4 Bb)``: column 4 b + 2 s + h holds the multiplicity of each donor in half h + 1 of split s + 1 of
replicate b (0 when the donor is in the other half or absent); :func:`columns` gives b, s and h of every column.
Half-scores of a block have this column order: ``(n, 4 Bb)``.

:func:`run` evaluates all the replicates of one dataset in blocks (``block_size``, default 100): at 9,399 edges a
block holds arrays of 30 MB per property (raw and transformed half-scores) and of 8 MB (edge weights).  Nothing in
the result depends on the block size.
"""
from __future__ import annotations

import time
from typing import Callable, Mapping, NamedTuple, Sequence

import numpy as np

from sagmb.assoc import estimator, splits
from sagmb.assoc.estimator import PairBlock, SplitQuantities

B = 500                        # the replicates of ``assoc.bootstrap``
N_SPLITS = 2                   # splits of a replicate
N_COLUMNS = 2 * N_SPLITS       # its half-score columns: (split 1, half 1), (split 1, half 2), (split 2, ...)
BLOCK_SIZE = 100               # replicates evaluated together by :func:`run`
CONTINUOUS = "continuous"      # the property is RIN-transformed, unweighted, over the edges where it is defined
BINARY = "binary"              # the property is 1{score > 0}
KINDS = (CONTINUOUS, BINARY)
STAGES = ("draws", "weights", "scores", "transform", "evaluate")     # the keys of ``timings``


# ----------------------------------------------------------------------------
# Draws
# ----------------------------------------------------------------------------


def pigeonhole(gen: np.random.Generator, n_units: int) -> np.ndarray:
    """Multinomial(n_units; uniform) weights over ``n_units`` units: the number of times each unit comes up in
    ``n_units`` draws with replacement (one call ``gen.integers(0, n_units, size=n_units)``).  int64
    ``(n_units,)`` with sum ``n_units``."""
    n = int(n_units)
    if n < 1:
        raise ValueError("pigeonhole weights need at least one unit")
    return np.bincount(gen.integers(0, n, size=n), minlength=n).astype(np.int64, copy=False)


def draw_replicate(gen: np.random.Generator, n_donors: int, n_tf: int,
                   n_tg: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The five draws of a bootstrap replicate from ONE generator, in this order: the donor draw (``n_donors``
    draws with replacement, as multiplicities), the donor order of split 1, the donor order of split 2 (each a
    permutation of the distinct drawn donors; ``splits.draw_replicate``), the TF weights and the target weights
    (:func:`pigeonhole`).

    Returns ``(mult (D,), orders (2, D), w_tf (n_T,), w_tg (n_G,))``, all int64; an order is padded with -1.
    """
    mult, orders = splits.draw_replicate(gen, n_donors)
    return mult, orders, pigeonhole(gen, n_tf), pigeonhole(gen, n_tg)


class Draws(NamedTuple):
    """The draws of a block of Bb replicates (module docstring for the layout)."""

    mult: np.ndarray             # (D, Bb) int64: the multiplicity of each donor
    half: np.ndarray             # (D, Bb, 2) int8: 1 or 2, the half in split 1 and in split 2; 0 = not drawn
    V: np.ndarray                # (D, 4 Bb) int64: the weight matrix of the 4 Bb halves
    w_tf: np.ndarray             # (n_T, Bb) int64
    w_tg: np.ndarray             # (n_G, Bb) int64
    generators: tuple            # the Bb generators, each advanced past its five draws


def columns(n_replicates: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replicate b, split s (0 or 1) and half h (0 or 1) of each of the 4 Bb half columns of a block: three int64
    arrays ``(4 Bb,)``; column 4 b + 2 s + h."""
    c = np.arange(N_COLUMNS * int(n_replicates), dtype=np.int64)
    return c // N_COLUMNS, (c // 2) % N_SPLITS, c % 2


def draw_block(generators: Sequence[np.random.Generator], counts, n_tf: int, n_tg: int) -> Draws:
    """The draws of a block of replicates and their splits.

    ``generators``: one per replicate, each used for the five draws of :func:`draw_replicate` and nothing else.
    ``counts``: int ``(D, K)``, the state counts of the split rule (one column per state term).  The two splits of
    a replicate follow ``splits.split_batch`` with the replicate's multiplicities.
    """
    counts = np.asarray(counts)
    if counts.ndim != 2:
        raise ValueError("the state counts are a matrix (donors, state terms)")
    n_donors, nb = counts.shape[0], len(generators)
    if nb < 1:
        raise ValueError("a block has at least one replicate")
    mult = np.empty((nb, n_donors), dtype=np.int64)
    orders = np.empty((nb, N_SPLITS, n_donors), dtype=np.int64)
    w_tf = np.empty((int(n_tf), nb), dtype=np.int64)
    w_tg = np.empty((int(n_tg), nb), dtype=np.int64)
    for b, gen in enumerate(generators):
        mult[b], orders[b], w_tf[:, b], w_tg[:, b] = draw_replicate(gen, n_donors, n_tf, n_tg)
    twice = np.repeat(mult, N_SPLITS, axis=0)                               # row 2 b + s: split s of replicate b
    half = splits.split_batch(orders.reshape(nb * N_SPLITS, n_donors), counts, twice)
    return Draws(np.ascontiguousarray(mult.T),
                 np.ascontiguousarray(half.reshape(nb, N_SPLITS, n_donors).transpose(2, 0, 1)),
                 splits.halves_matrix(half, twice), w_tf, w_tg, tuple(generators))


def edge_weights(w_tf, w_tg, tf, tg) -> np.ndarray:
    """w_e = w_a w_c: float64 ``(n, Bb)`` from the TF weights ``(n_T, Bb)``, the target weights ``(n_G, Bb)`` and
    the TF and target index of each edge (``tf``, ``tg``: int ``(n,)``)."""
    out = np.asarray(w_tf, dtype=np.float64)[tf]
    out *= np.asarray(w_tg, dtype=np.float64)[tg]
    return out


# ----------------------------------------------------------------------------
# Evaluation of a block
# ----------------------------------------------------------------------------


class Block(NamedTuple):
    """What the caller's ``scores`` function receives for a block of Bb replicates."""

    first: int                   # the place of the block's first replicate among the replicates of the run
    V: np.ndarray                # (D, 4 Bb) int64: the weight matrix of the halves, column 4 b + 2 s + h
    weights: np.ndarray | None   # (n, Bb) float64 edge weights w_e; None with unit weights
    mult: np.ndarray             # (D, Bb)
    half: np.ndarray             # (D, Bb, 2)
    w_tf: np.ndarray             # (n_T, Bb)
    w_tg: np.ndarray             # (n_G, Bb)
    generators: tuple            # the block's generators, for further draws of a replicate


def transform(scores, kind: str) -> np.ndarray:
    """The half-scores of a property as the estimator takes them: for :data:`CONTINUOUS` the rank-inverse-normal
    transform of each column, unweighted, over the edges where it is defined (``estimator.rin``); for
    :data:`BINARY` 1{score > 0}.  NaN (not defined) stays NaN.  ``scores``: ``(n, H)``; a new float64 array."""
    if kind == CONTINUOUS:
        return estimator.rin(scores)
    if kind == BINARY:
        # 1 above 0, 0 at or below it; maximum and sign both keep NaN
        return np.sign(np.maximum(np.asarray(scores, dtype=np.float64), 0.0))
    raise ValueError(f"the kind of a property is one of {KINDS}, not {kind!r}")


def _transformed(scored: Mapping[str, tuple], kinds: Mapping[str, tuple[str, str]]) -> dict[str, tuple]:
    """Variant -> the two transformed arrays; an array that serves several variants with one kind is transformed
    once."""
    if set(scored) != set(kinds):
        raise ValueError(f"the variants scored {sorted(scored)} are not those with kinds {sorted(kinds)}")
    done: dict[tuple[int, str], np.ndarray] = {}
    out = {}
    for name in kinds:
        pair = tuple(scored[name])
        if len(pair) != 2:
            raise ValueError(f"the scores of {name!r} are the two arrays (X, Y)")
        ready = []
        for raw, kind in zip(pair, kinds[name]):
            key = (id(raw), kind)
            if key not in done:
                if np.ndim(raw) != 2 or np.shape(raw)[1] % N_COLUMNS:
                    raise ValueError(f"the half-scores of {name!r} must have shape (n, 4 Bb), not {np.shape(raw)}")
                done[key] = transform(raw, kind)
            ready.append(done[key])
        out[name] = (ready[0], ready[1])
    return out


def _evaluated(ready: Mapping[str, tuple], kinds: Mapping[str, tuple[str, str]],
               weights: np.ndarray | None) -> dict[str, PairBlock]:
    """Variant -> the estimator on its transformed half-scores: half 1 in the even columns, half 2 in the odd
    ones, 2 adjacent splits per replicate."""
    return {name: estimator.evaluate_block(x[:, 0::2], x[:, 1::2], y[:, 0::2], y[:, 1::2],
                                           binary_x=kinds[name][0] == BINARY, binary_y=kinds[name][1] == BINARY,
                                           weights=weights, splits_per_replicate=N_SPLITS)
            for name, (x, y) in ready.items()}


def evaluate(scored: Mapping[str, tuple], kinds: Mapping[str, tuple[str, str]],
             weights: np.ndarray | None) -> dict[str, PairBlock]:
    """The estimator on the half-scores of a block, per variant.

    ``scored``: variant -> (X, Y), raw half-scores ``(n, 4 Bb)`` in the column order of the module docstring, NaN
    where a score is missing.  ``kinds``: variant -> (kind of X, kind of Y).  ``weights``: ``(n, Bb)`` edge
    weights, or None for w_e = 1.  Each property is transformed (:func:`transform`) and the pair goes through
    ``estimator.evaluate_block`` with 2 splits per replicate.  Returns variant -> ``PairBlock`` with fields
    ``(Bb,)`` and per-split arrays ``(Bb, 2)``.
    """
    return _evaluated(_transformed(scored, kinds), kinds, weights)


def concatenate(blocks: Sequence[PairBlock]) -> PairBlock:
    """The ``PairBlock`` of several blocks of replicates, in their order."""
    split = SplitQuantities(*(np.concatenate([getattr(b.split, f) for b in blocks])
                              for f in SplitQuantities._fields))
    return PairBlock(*(np.concatenate([getattr(b, f) for b in blocks]) for f in PairBlock._fields[:-1]), split)


class BootResult(NamedTuple):
    """All the replicates of one dataset."""

    pairs: dict                  # variant -> PairBlock: rel*_X, rel*_Y, r^x*, rhohat*, z*, flags; fields (B,)
    w_tf: np.ndarray             # (n_T, B) int64: the TF weights of every replicate
    w_tg: np.ndarray             # (n_G, B) int64
    mult: np.ndarray             # (D, B) int64
    half: np.ndarray             # (D, B, 2) int8


def run(generators: Sequence[np.random.Generator], scores: Callable[[Block], Mapping[str, tuple]],
        kinds: Mapping[str, tuple[str, str]], *, tf, tg, counts, n_tf: int | None = None, n_tg: int | None = None,
        block_size: int = BLOCK_SIZE, unit_weights: bool = False, timings: dict | None = None) -> BootResult:
    """The bootstrap replicates of one dataset (``assoc.bootstrap`` (1) to (5)), in blocks.

    ``generators``: one generator per replicate (B of them); replicate b takes its five draws from generator b
    (:func:`draw_replicate`), which is then handed to ``scores`` inside the block and stays with the caller.
    ``scores``: called once per block with a :class:`Block`; returns variant -> (X, Y), the raw half-scores of the
    two properties, each ``(n, 4 Bb)`` in the column order of ``Block.V`` (column c = the half with donor
    multiplicities ``V[:, c]``), NaN where a score is missing.  ``kinds``: variant -> (kind of X, kind of Y),
    :data:`CONTINUOUS` or :data:`BINARY`.  ``tf``, ``tg``: int ``(n,)``, the TF and the target index of each edge;
    ``n_tf``, ``n_tg``: the numbers of TFs and targets (default: the largest index + 1).  ``counts``: int
    ``(D, K)``, the state counts of the split rule.

    Each block: the draws (:func:`draw_block`), the edge weights (:func:`edge_weights`), the caller's scores, the
    transforms and the estimator (:func:`evaluate`).  With ``unit_weights`` the same draws are made and the
    estimator runs with w_e = 1 (the donor-only form); ``Block.weights`` is then None.  ``timings``: a dict to
    which the seconds spent in each of :data:`STAGES` are added.

    Returns a :class:`BootResult`: per variant a ``PairBlock`` over the B replicates, and the draws of all of
    them.
    """
    tf = np.asarray(tf)
    tg = np.asarray(tg)
    if tf.ndim != 1 or tf.shape != tg.shape or not len(tf):
        raise ValueError("tf and tg give the TF and the target index of each edge")
    n_tf = int(tf.max()) + 1 if n_tf is None else int(n_tf)
    n_tg = int(tg.max()) + 1 if n_tg is None else int(n_tg)
    if tf.min() < 0 or tg.min() < 0 or tf.max() >= n_tf or tg.max() >= n_tg:
        raise ValueError("a TF or target index lies outside 0..n - 1")
    if int(block_size) < 1 or not len(generators):
        raise ValueError("a run needs at least one replicate and a positive block size")
    for name, pair in kinds.items():
        if len(pair) != 2 or any(k not in KINDS for k in pair):
            raise ValueError(f"the kinds of {name!r} are two of {KINDS}, not {pair!r}")
    spent = dict.fromkeys(STAGES, 0.0)
    parts: dict[str, list[PairBlock]] = {name: [] for name in kinds}
    draws = []
    clock = time.perf_counter()

    def lap(stage: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        spent[stage] += now - clock
        clock = now

    for first in range(0, len(generators), int(block_size)):
        d = draw_block(generators[first:first + int(block_size)], counts, n_tf, n_tg)
        lap("draws")
        weights = None if unit_weights else edge_weights(d.w_tf, d.w_tg, tf, tg)
        lap("weights")
        scored = scores(Block(first, d.V, weights, d.mult, d.half, d.w_tf, d.w_tg, d.generators))
        lap("scores")
        for pair in scored.values():
            for raw in pair:
                if np.shape(raw) != (len(tf), d.V.shape[1]):
                    raise ValueError(f"half-scores of a block have shape {(len(tf), d.V.shape[1])}, "
                                     f"not {np.shape(raw)}")
        ready = _transformed(scored, kinds)
        lap("transform")
        for name, block in _evaluated(ready, kinds, weights).items():
            parts[name].append(block)
        lap("evaluate")
        draws.append(d)
    if timings is not None:
        for stage in STAGES:
            timings[stage] = timings.get(stage, 0.0) + spent[stage]
    return BootResult({name: concatenate(blocks) for name, blocks in parts.items()},
                      np.concatenate([d.w_tf for d in draws], axis=1), np.concatenate([d.w_tg for d in draws], axis=1),
                      np.concatenate([d.mult for d in draws], axis=1), np.concatenate([d.half for d in draws], axis=1))


# ----------------------------------------------------------------------------
# Exclusions
# ----------------------------------------------------------------------------


class Exclusions(NamedTuple):
    """The replicates of a pair that are left out of its intervals, counted over all B."""

    n_relstar_x: int             # replicates with rel*_X <= 0
    n_relstar_y: int             # replicates with rel*_Y <= 0
    n_relstar_any: int           # either: the exclusion count of ``assoc.bootstrap``
    n_undefined: int             # other replicates without a rhohat* (a rel* or r^x* that is not defined)
    kept: np.ndarray             # bool (B,): the replicates of the intervals
    n_kept: int                  # B'


def exclusions(block: PairBlock) -> Exclusions:
    """The exclusion counts of a pair (``assoc.bootstrap``): a replicate with rel*_X <= 0 or rel*_Y <= 0 is left
    out of the pair's intervals; ``n_relstar_x``, ``n_relstar_y`` and ``n_relstar_any`` count them over all B.  A
    replicate that has no rhohat* for another reason (a rel* or an r^x* that is not defined: NaN) is left out too
    and counted apart, in ``n_undefined``.  The kept replicates are those with a rhohat*; ``PairBlock.z`` is NaN
    for every other one, which is the input that ``sagmb.assoc.decision`` takes, and B' = ``n_kept`` is the number
    of its values."""
    with np.errstate(invalid="ignore"):
        bad_x = np.asarray(block.rel_x) <= 0
        bad_y = np.asarray(block.rel_y) <= 0
    bad = bad_x | bad_y
    kept = ~bad & ~np.isnan(block.z)
    return Exclusions(int(bad_x.sum()), int(bad_y.sum()), int(bad.sum()), int((~bad & ~kept).sum()), kept,
                      int(kept.sum()))


def mean_relstar(block: PairBlock, kept: np.ndarray | None = None) -> tuple[float, float]:
    """The mean rel* of each property, to be read next to rel^: 'the attenuation of the bootstrap reliabilities'
    (``assoc.bootstrap``).  By default over all B replicates (those where the rel* is defined), so that the
    replicates with rel* <= 0 count; with a mask ``kept`` (B,), over those replicates only."""
    out = []
    for rel in (np.asarray(block.rel_x, dtype=float), np.asarray(block.rel_y, dtype=float)):
        ok = ~np.isnan(rel) if kept is None else ~np.isnan(rel) & np.asarray(kept, dtype=bool)
        out.append(float(rel[ok].mean()) if ok.any() else float("nan"))
    return out[0], out[1]
