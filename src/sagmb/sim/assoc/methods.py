"""Methods of the C4 simulation: score arrays in, the values of one record row per method out.

Keys followed (``PRESPECIFIED``): ``sim.assoc_methods`` (N1, N2, N3, P, P-split, P-pig50, P-latent, P-RIN,
P-partial-half, P-partial-full, MoM, and what every replicate records), ``assoc.estimator`` (the point estimate on
the 50 splits), ``assoc.bootstrap`` (which bootstrap replicates are left out, their counts, SE^boot, the mean
rel*), ``assoc.decision`` (intervals, p-values and claims, through ``sagmb.assoc.decision``), ``assoc.gate`` and
``assoc.kappa_se_rule`` (the pilot quantities n_XY, deff^ and SE^0 of a replicate), ``assoc.partial`` (the
residualised form), ``assoc.sensitivities`` (the method of moments), ``shared.fisher_z_variance`` (the Spearman
variance 1.06 / (n - 3) of N1 and N2) and ``sim.assoc_metrics`` (what a table needs from a row).

Every function is pure: arrays and, where it draws, a ``numpy.random.Generator``.  Edges are on axis 0 and the
splits or halves on the last axis; NaN marks a score that an edge does not have.  A row is a plain dict of scalars
with the field names of :data:`FIELDS`; :func:`row` joins the parts of a row and fills what a cell does not
compute.  The cell, the replicate index and the pair are added by the caller.

* **P** (and **P-latent**, **P-RIN**, **P-partial-half**, **P-partial-full**, which are P on other inputs).
  :func:`point`: the half-scores of the 50 splits are transformed once (rank-inverse-normal with average ranks for
  a continuous property, 1{score > 0} for a 0/1 property), ``assoc.estimator`` gives rel^_X, rel^_Y, r^x, rhohat
  with its clip flag and z^, and the row also holds the mean half prevalence of a 0/1 property, the missing
  shares, the pilot quantities and the comparator P-split.  :func:`boot`: from the estimates of the bootstrap
  replicates, the counts of replicates with rel* <= 0, the kept z*, the order-statistic intervals, coverage,
  p-values, claims, SE^boot and the mean rel*.
* **P-pig50** (:func:`pig50`): the pigeonhole weights of P's bootstrap replicates applied to the transformed
  half-scores of the 50 splits, the estimator recomputed per weight draw, then :func:`boot`.
* **Partial family** (:func:`partial_scores`, :func:`partial_point`, :func:`partial_block`): each half-score is
  residualised on the splines of the fixed covariates and of the covariate of its half before the transform; the
  full-data form takes G^full = (G^(1) + G^(2)) / 2 of the split in both halves (:func:`full_covariate`).
* **N1**, **N2** (:func:`n1_n2`): the Spearman correlation r of the full-data scores, z = fisher_z(r), SE =
  sqrt(1.06 / (n - 3)); N1 is the association test p = 2 Phi(-|z| / SE) with 'orthogonal' when p > 0.05, N2 the
  TOST on the same z.  **N3** (:func:`n3`): the same z with the pigeonhole SE, the SD of fisher_z of the weighted
  Pearson correlation of the rank-inverse-normal full-data scores over B = 200 TF x target multinomial
  reweightings.
* **MoM** (:func:`mom`): the method of moments of ``assoc.sensitivities`` on the raw scores.

Status (:data:`OK` and the failure reasons): a row whose statistic exists is 'ok'; a P row with a split-averaged
rel^ <= 0 is 'ok' without rhohat; 'no finite rhohat' when a reliability or r^x is not defined (or, for N1 to N3
and MoM, the statistic is not); 'failed tetrachoric or biserial fit' when a fit of the point estimate did not
converge.  'failed split' belongs to the caller.  Whether a replicate is assessable is not stored.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from scipy.special import ndtr
from scipy.stats import rankdata

from sagmb.assoc import decision as dc
from sagmb.assoc import estimator as est
from sagmb.assoc import gate
from sagmb.assoc import partial as pt
from sagmb.common import fisher_z, fisher_z_var

ALPHA = dc.ALPHA
DELTAS = dc.DELTAS                         # (0.1, 0.2, 0.3)
B_N3 = 200                                 # reweightings of N3
Z95 = 1.96                                 # the 95% limits of N1 and N3: z +- 1.96 SE
Z90 = 1.645                                # the 90% limits printed for N2 and N3: z +- 1.645 SE

OK = "ok"
NO_RHOHAT = "no finite rhohat"
FAILED_FIT = "failed tetrachoric or biserial fit"
FAILED_SPLIT = "failed split"              # set by the caller when the split rule fails
STATUSES = (OK, NO_RHOHAT, FAILED_FIT, FAILED_SPLIT)

_EQ = {0.1: "01", 0.2: "02", 0.3: "03"}    # suffix of the fields of each margin

# ----------------------------------------------------------------------------
# Field names
# ----------------------------------------------------------------------------

POINT_FIELDS = ("status", "truth", "rhohat", "z_hat", "clipped", "rel_x", "rel_y", "rel_x_unres", "rel_y_unres",
                "r_cross", "n_rel_x", "n_rel_y", "n_cross", "p_half", "miss_x", "miss_y", "n_xy", "deff", "se_0",
                "icc_x_t", "icc_x_g", "icc_y_t", "icc_y_g")
TEST_FIELDS = ("z_lo95", "z_hi95", "covered", "p_assoc", "assoc_claim", "z_lo90", "z_hi90", "p_eq_01", "p_eq_02",
               "p_eq_03", "eq_claim_01", "eq_claim", "eq_claim_03", "eq_claim_a3")
BOOT_FIELDS = ("B", "B_kept", "n_relstar_x", "n_relstar_y", "n_relstar_any", "n_star_undefined") + TEST_FIELDS + \
              ("se_boot", "rel_star_x", "rel_star_y")
PSPLIT_FIELDS = ("status", "truth", "rhohat", "z_hat", "n_used", "n_dropped")
PIG50_FIELDS = ("status", "truth", "rhohat", "z_hat") + BOOT_FIELDS
N1_FIELDS = ("status", "truth", "n_xy", "rhohat", "z_hat", "se_z", "p_assoc", "assoc_claim", "orthogonal",
             "z_lo95", "z_hi95", "covered")
N2_FIELDS = ("status", "truth", "n_xy", "rhohat", "z_hat", "se_z", "z_lo90", "z_hi90", "p_eq_01", "p_eq_02",
             "p_eq_03", "eq_claim_01", "eq_claim", "eq_claim_03", "eq_claim_a3")
N3_FIELDS = ("status", "truth", "n_xy", "rhohat", "z_hat", "se_z", "B", "B_kept") + TEST_FIELDS
MOM_FIELDS = ("status", "truth", "rhohat", "z_hat", "clipped", "cov", "var_x", "var_y", "n_xy")

FIELDS = {
    "N1": N1_FIELDS, "N2": N2_FIELDS, "N3": N3_FIELDS,
    "P": POINT_FIELDS + BOOT_FIELDS, "P-latent": POINT_FIELDS + BOOT_FIELDS,
    "P-partial-half": POINT_FIELDS + BOOT_FIELDS,
    "P-RIN": POINT_FIELDS, "P-partial-full": POINT_FIELDS,
    "P-split": PSPLIT_FIELDS, "P-pig50": PIG50_FIELDS, "MoM": MOM_FIELDS,
}
FLAG_FIELDS = frozenset({"clipped", "covered", "assoc_claim", "orthogonal", "eq_claim_01", "eq_claim", "eq_claim_03",
                         "eq_claim_a3"})                    # 0 or 1, None when the row has no value
COUNT_FIELDS = frozenset({"n_rel_x", "n_rel_y", "n_cross", "B", "B_kept", "n_relstar_x", "n_relstar_y",
                          "n_relstar_any", "n_star_undefined", "n_used", "n_dropped"})   # int, None without a value
TEXT_FIELDS = frozenset({"status"})
ALL_FIELDS = tuple(dict.fromkeys(f for fields in FIELDS.values() for f in fields))
FLOAT_FIELDS = frozenset(ALL_FIELDS) - FLAG_FIELDS - COUNT_FIELDS - TEXT_FIELDS   # float, NaN without a value


def missing(field: str):
    """The value of a field that a row does not compute: NaN for a float, None for a flag or a count."""
    if field in FLOAT_FIELDS:
        return math.nan
    if field in FLAG_FIELDS or field in COUNT_FIELDS:
        return None
    raise KeyError(f"{field!r} has no missing value")


def row(method: str, *parts: dict, **values) -> dict:
    """The row of ``method`` with the fields of ``FIELDS[method]`` in their order: the dicts ``parts`` and the
    keyword values joined (later ones win), other fields of the parts dropped, fields without a value filled by
    :func:`missing`.  ``status`` must be given."""
    merged: dict = {}
    for part in parts:
        merged.update(part)
    merged.update(values)
    unknown = set(values) - set(FIELDS[method])
    if unknown:
        raise KeyError(f"{method} has no field {sorted(unknown)}")
    if "status" not in merged:
        raise KeyError("a row needs its status")
    return {f: merged[f] if f in merged else missing(f) for f in FIELDS[method]}


def _f(value) -> float:
    return float(value)


def _flag(value) -> int | None:
    return None if value is None else int(bool(value))


# ----------------------------------------------------------------------------
# P: the point estimate on the splits
# ----------------------------------------------------------------------------


class Point(NamedTuple):
    """The point part of P for one pair.

    ``row``: the fields ``POINT_FIELDS``; ``psplit``: the fields ``PSPLIT_FIELDS`` of the comparator P-split;
    ``scores``: (x1, x2, y1, y2) as the estimator takes them, each (n, R) in column order: rank-inverse-normal
    scores of a continuous property, 0/1/NaN of a 0/1 property; ``block``: the estimator's result (one replicate,
    per-split arrays (1, R)); ``binary_x``, ``binary_y``: the kinds."""

    row: dict
    psplit: dict
    scores: tuple
    block: est.PairBlock
    binary_x: bool
    binary_y: bool


def transform(a1, a2, binary: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """The half-scores of one property as the estimator takes them: the rank-inverse-normal transform of each
    column (average ranks, over the edges with a score) or, for a 0/1 property, the indicator 1{score > 0};
    NaN stays NaN.  Arrays (n, R) in column order."""
    if not binary:
        return est.rin(a1), est.rin(a2)
    out = []
    for a in (a1, a2):
        a = np.asarray(a, dtype=float)
        out.append(np.asfortranarray(np.where(np.isnan(a), np.nan, (a > 0).astype(float))))
    return out[0], out[1]


def point_from_scores(tx1, tx2, ty1, ty2, nd: gate.Nodes, truth: float = math.nan, *, binary_x: bool = False,
                      binary_y: bool = False, max_iter: int = est.MAX_ITER) -> Point:
    """:func:`point` on half-scores that are already transformed (:func:`transform`)."""
    block = est.evaluate_block(tx1, tx2, ty1, ty2, binary_x=binary_x, binary_y=binary_y, max_iter=max_iter)
    rel_x, rel_y, r_cross = _f(block.rel_x[0]), _f(block.rel_y[0]), _f(block.r_cross[0])
    rhohat = _f(block.rhohat[0])
    if bool(block.failed[0]):
        status = FAILED_FIT
    elif math.isnan(rel_x) or math.isnan(rel_y) or math.isnan(r_cross):
        status = NO_RHOHAT
    else:
        status = OK                                   # also with a rel^ <= 0: 'ok' without rhohat
    p_half = math.nan
    if binary_x:
        p_half = gate.mean_half_prevalence(tx1, tx2)
    elif binary_y:
        p_half = gate.mean_half_prevalence(ty1, ty2)
    pilot = gate.pilot_pair(tx1, tx2, ty1, ty2, nd)
    se_0 = gate.se0(pilot.deff, pilot.n, rel_x, rel_y, p_half if (binary_x or binary_y) else None)
    point_row = {
        "status": status, "truth": _f(truth), "rhohat": rhohat, "z_hat": _f(block.z[0]),
        "clipped": _flag(block.clipped[0]), "rel_x": rel_x, "rel_y": rel_y, "rel_x_unres": math.nan,
        "rel_y_unres": math.nan, "r_cross": r_cross, "n_rel_x": int(block.n_rel_x[0]),
        "n_rel_y": int(block.n_rel_y[0]), "n_cross": int(block.n_cross[0]), "p_half": _f(p_half),
        "miss_x": _f(est.missing_share(tx1, tx2).mean), "miss_y": _f(est.missing_share(ty1, ty2).mean),
        "n_xy": _f(pilot.n), "deff": _f(pilot.deff), "se_0": _f(se_0), "icc_x_t": _f(pilot.icc_x_t),
        "icc_x_g": _f(pilot.icc_x_g), "icc_y_t": _f(pilot.icc_y_t), "icc_y_g": _f(pilot.icc_y_g),
    }
    ps = est.p_split(block.split.rel_x, block.split.rel_y, block.split.r_cross)
    ps_rho = _f(ps.rho[0])
    psplit = {"status": FAILED_FIT if status == FAILED_FIT else (NO_RHOHAT if math.isnan(ps_rho) else OK),
              "truth": _f(truth), "rhohat": ps_rho, "z_hat": _f(ps.z[0]), "n_used": int(ps.n_used[0]),
              "n_dropped": int(ps.n_nonpositive[0])}
    return Point(point_row, psplit, (tx1, tx2, ty1, ty2), block, bool(binary_x), bool(binary_y))


def point(x1, x2, y1, y2, nd: gate.Nodes, truth: float = math.nan, *, binary_x: bool = False,
          binary_y: bool = False, max_iter: int = est.MAX_ITER) -> Point:
    """The point part of P from the raw half-scores of the splits (``assoc.estimator`` on the R = 50 splits).

    ``x1``, ``x2``, ``y1``, ``y2``: (n, R), half 1 and half 2 of X and of Y, column r = split r, NaN where an edge
    has no score.  ``binary_x`` / ``binary_y``: the property is 0/1 and enters as 1{score > 0} (P-latent takes the
    observed score of arm E with ``binary_y=True``; at most one flag).  ``nd``: ``gate.nodes(tf, tg, n_T, n_G)``
    of the structure.  ``truth``: the correlation the row is compared with (copied into the row).

    The row has the split-averaged rel^_X and rel^_Y (tetrachoric for a 0/1 property), r^x, rhohat (NaN when a
    rel^ is not positive), its clip flag, z^, the number of splits in each average, the mean half prevalence
    ``p_half`` of a 0/1 property, the mean share of edges missing per property, and the pilot quantities ``n_xy``,
    ``deff``, ``se_0`` (with the factor f of a 0/1 property) and the four icc.  P-RIN is this function on the
    observed scores with both properties continuous."""
    tx1, tx2 = transform(x1, x2, binary_x)
    ty1, ty2 = transform(y1, y2, binary_y)
    return point_from_scores(tx1, tx2, ty1, ty2, nd, truth, binary_x=binary_x, binary_y=binary_y,
                             max_iter=max_iter)


# ----------------------------------------------------------------------------
# P: the bootstrap replicates
# ----------------------------------------------------------------------------


class Boot(NamedTuple):
    """The bootstrap part of a row: ``row`` holds the fields ``BOOT_FIELDS``; ``z_kept`` the kept z* (B',)."""

    row: dict
    z_kept: np.ndarray


def _tests(summary: dc.BootSummary, z_truth: float) -> dict:
    has95 = not math.isnan(float(summary.z_lo95))
    out = {"z_lo95": _f(summary.z_lo95), "z_hi95": _f(summary.z_hi95),
           "covered": _flag(summary.covered(z_truth)) if has95 and not math.isnan(z_truth) else None,
           "p_assoc": _f(summary.p_assoc), "assoc_claim": _flag(summary.claim_assoc()),
           "z_lo90": _f(summary.z_lo90), "z_hi90": _f(summary.z_hi90)}
    for delta, tag in _EQ.items():
        out[f"p_eq_{tag}"] = _f(summary.p_equiv_at(delta))
        out["eq_claim" if tag == "02" else f"eq_claim_{tag}"] = _flag(summary.claim_equiv(delta))
    out["eq_claim_a3"] = _flag(summary.claim_equiv(dc.DELTA, ALPHA / 3))
    return out


def boot(block, truth: float = math.nan) -> Boot:
    """The bootstrap part of P from the estimates of its B bootstrap replicates (``assoc.bootstrap``).

    ``block``: an ``estimator.PairBlock`` with fields of shape (B,), one entry per bootstrap replicate (``rel_x``,
    ``rel_y`` = rel*, ``z`` = z* = fisher_z(rhohat*)), or a sequence of such blocks in the order of the replicates
    (joined).  A replicate with rel*_X <= 0 or rel*_Y <= 0 is left out of the intervals:
    ``n_relstar_x``, ``n_relstar_y`` and ``n_relstar_any`` count them over all B.  A replicate without a z* for
    another reason (a rel* or r^x* that is not defined) is left out too and counted in ``n_star_undefined``.
    ``B_kept`` = B'.  From the kept z* (``sagmb.assoc.decision``): the 95% and 90% order-statistic limits on the z
    scale, ``covered`` (the closed 95% interval contains atanh(truth); None without an interval or a truth),
    p_A and p_E at Delta 0.1, 0.2 and 0.3, the association claim and the equivalence claims at level alpha
    (``eq_claim`` is Delta = 0.2) and at alpha / 3 for Delta = 0.2 (``eq_claim_a3``), SE^boot, and the means
    ``rel_star_x`` and ``rel_star_y`` of rel* over the kept replicates.  It does not read the point estimate, so a
    replicate without a point rhohat has its counts and its interval all the same."""
    blocks = [block] if isinstance(block, est.PairBlock) else list(block)
    rel_x, rel_y, z = (np.concatenate([np.atleast_1d(np.asarray(getattr(b, name), dtype=float)) for b in blocks])
                       for name in ("rel_x", "rel_y", "z"))
    if not (rel_x.ndim == 1 and rel_x.shape == rel_y.shape == z.shape):
        raise ValueError("the block holds one entry per bootstrap replicate")
    with np.errstate(invalid="ignore"):
        bad_x, bad_y = rel_x <= 0, rel_y <= 0
    bad = bad_x | bad_y
    keep = ~bad & np.isfinite(z)
    summary = dc.summarise(np.where(keep, z, np.nan), ALPHA, DELTAS)
    z_truth = math.nan if math.isnan(truth) else float(np.arctanh(truth))
    out = {"B": int(z.size), "B_kept": int(summary.n_kept), "n_relstar_x": int(bad_x.sum()),
           "n_relstar_y": int(bad_y.sum()), "n_relstar_any": int(bad.sum()),
           "n_star_undefined": int((~bad & ~keep).sum())}
    out.update(_tests(summary, z_truth))
    out["se_boot"] = _f(summary.se_boot)
    out["rel_star_x"] = _f(rel_x[keep].mean()) if keep.any() else math.nan
    out["rel_star_y"] = _f(rel_y[keep].mean()) if keep.any() else math.nan
    return Boot({f: out[f] for f in BOOT_FIELDS}, z[keep])


# ----------------------------------------------------------------------------
# P-pig50
# ----------------------------------------------------------------------------


def edge_weights(w_tf, w_tg, tf, tg) -> np.ndarray:
    """Pigeonhole edge weights w_e = w_a w_c: ``w_tf`` (n_T, B) and ``w_tg`` (n_G, B) counts, ``tf`` and ``tg`` the
    TF and target index of each edge; returns float64 (n, B)."""
    w_tf, w_tg = np.asarray(w_tf), np.asarray(w_tg)
    if w_tf.ndim != 2 or w_tg.ndim != 2 or w_tf.shape[1] != w_tg.shape[1]:
        raise ValueError("TF and target weights need one column per draw")
    out = np.take(w_tf, np.asarray(tf), axis=0).astype(np.float64)
    out *= np.take(w_tg, np.asarray(tg), axis=0)
    return out


def pig50(pt_: Point, weights, truth: float = math.nan) -> Boot:
    """P-pig50: every column of the edge weights ``weights`` (n, B) (the pigeonhole weights of P's bootstrap
    replicates, :func:`edge_weights`) applied to the transformed half-scores of the splits of ``pt_``, which stay
    as they are (no donor resampling, no recomputed half-score); ``assoc.estimator`` is recomputed from the
    weighted moments of each draw over all the splits, and the draws are summarised as bootstrap replicates
    (:func:`boot`: a draw with a rel* <= 0 is left out; order-statistic intervals on z)."""
    tx1, tx2, ty1, ty2 = pt_.scores
    block = est.evaluate_block(tx1, tx2, ty1, ty2, binary_x=pt_.binary_x, binary_y=pt_.binary_y, weights=weights,
                               crossed=True)
    return boot(block, truth)


def pig50_row(pt_: Point, weights, truth: float = math.nan) -> dict:
    """The row of P-pig50: the status, rhohat and z^ of P's point estimate and the fields of :func:`pig50`."""
    b = pig50(pt_, weights, truth)
    return row("P-pig50", b.row, status=pt_.row["status"], truth=_f(truth), rhohat=pt_.row["rhohat"],
               z_hat=pt_.row["z_hat"])


# ----------------------------------------------------------------------------
# Partial family (arm B)
# ----------------------------------------------------------------------------


def full_covariate(g1, g2) -> np.ndarray:
    """G^full = (G^(1) + G^(2)) / 2 of each split: the covariate of the full-data form, used in both halves."""
    return 0.5 * (np.asarray(g1, dtype=float) + np.asarray(g2, dtype=float))


def _fixed(cov) -> pt.FixedBasis:
    return cov if isinstance(cov, pt.FixedBasis) else pt.fixed_basis(cov)


def partial_scores(x1, x2, y1, y2, cov, g1, g2, weights=None) -> tuple:
    """The residualised half-scores (rx1, rx2, ry1, ry2) of ``assoc.partial``: each half-score of X and of Y
    regressed on the intercept, the splines of the fixed covariates and the splines of the covariate of its half.

    ``x1``, ``x2``, ``y1``, ``y2``: raw half-scores (n, H) (half 1 and half 2 of H splits); ``cov``: the fixed
    design covariates (n, 6), or their ``partial.FixedBasis`` built once per structure; ``g1``, ``g2``: the
    covariate of half 1 and of half 2, (n, H) (the same array twice for the full-data form); ``weights``: None
    (OLS), (n,) or (n, K) with K a divisor of H, weight column k serving the H / K consecutive splits (the splits
    of one bootstrap replicate are adjacent)."""
    fixed = _fixed(cov)
    rx1, ry1 = pt.residualise_block([np.asarray(x1, dtype=float), np.asarray(y1, dtype=float)], fixed, g1, weights)
    rx2, ry2 = pt.residualise_block([np.asarray(x2, dtype=float), np.asarray(y2, dtype=float)], fixed, g2, weights)
    return rx1, rx2, ry1, ry2


def partial_point(x1, x2, y1, y2, cov, g1, g2, nd: gate.Nodes, truth: float = math.nan,
                  unres: Point | None = None) -> Point:
    """The point part of P-partial-half (``g1``, ``g2`` the covariates of the two halves) or of P-partial-full
    (``g1`` = ``g2`` = :func:`full_covariate`): :func:`point` on the residualised half-scores.  ``rel_x`` and
    ``rel_y`` of the row are the residualised reliabilities; with ``unres``, the point part of P on the raw
    scores, ``rel_x_unres`` and ``rel_y_unres`` are its reliabilities."""
    out = point(*partial_scores(x1, x2, y1, y2, cov, g1, g2), nd, truth)
    if unres is not None:
        out.row["rel_x_unres"] = unres.row["rel_x"]
        out.row["rel_y_unres"] = unres.row["rel_y"]
    return out


def partial_block(x1, x2, y1, y2, cov, g1, g2, weights=None, splits_per_replicate: int | None = None
                  ) -> est.PairBlock:
    """The estimates of a block of bootstrap replicates of P-partial-half: the half-scores residualised with the
    weights of their replicate, transformed without weights, and ``assoc.estimator`` with the same weights.
    Arrays (n, H) with the ``splits_per_replicate`` splits of a replicate in adjacent columns; ``weights`` (n, B)
    with B = H / ``splits_per_replicate`` (or None, or (n,)).  :func:`boot` summarises the result."""
    rx1, rx2, ry1, ry2 = partial_scores(x1, x2, y1, y2, cov, g1, g2, weights)
    return est.evaluate_block(est.rin(rx1), est.rin(rx2), est.rin(ry1), est.rin(ry2), weights=weights,
                              splits_per_replicate=splits_per_replicate)


# ----------------------------------------------------------------------------
# N1, N2, N3
# ----------------------------------------------------------------------------


def spearman(xf, yf) -> tuple[float, int]:
    """Spearman correlation (average ranks) of two full-data score vectors over the edges with both, and their
    number; NaN when a vector is constant there or fewer than two edges have both."""
    x = np.asarray(xf, dtype=float)
    y = np.asarray(yf, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("the full-data scores are two vectors of one length")
    use = ~(np.isnan(x) | np.isnan(y))
    n = int(use.sum())
    if n < 2:
        return math.nan, n
    a = rankdata(x[use]) - (n + 1) / 2.0
    b = rankdata(y[use]) - (n + 1) / 2.0
    den = math.sqrt(float(a @ a) * float(b @ b))
    return (float(a @ b) / den if den > 0 else math.nan), n


def _p_equiv_normal(z: float, se: float, delta: float) -> float:
    """TOST p-value of the null |zeta| >= atanh(delta) for z ~ N(zeta, se^2): the larger of the two one-sided
    p-values; p <= level exactly when z +- Phi^-1(1 - level) se lies inside +-atanh(delta)."""
    a = math.atanh(delta)
    return float(max(ndtr((z - a) / se), ndtr(-(z + a) / se)))


def _normal_tests(z: float, se: float, z_truth: float) -> dict:
    """The fields ``TEST_FIELDS`` of a normal statistic z with standard error se (missing values without one)."""
    if not (math.isfinite(z) and math.isfinite(se) and se > 0):
        return {f: missing(f) for f in TEST_FIELDS}
    p_assoc = float(2.0 * ndtr(-abs(z) / se))
    out = {"z_lo95": z - Z95 * se, "z_hi95": z + Z95 * se,
           "covered": None if math.isnan(z_truth) else _flag(abs(z - z_truth) <= Z95 * se),
           "p_assoc": p_assoc, "assoc_claim": _flag(dc.leq(p_assoc, ALPHA)),
           "z_lo90": z - Z90 * se, "z_hi90": z + Z90 * se}
    for delta, tag in _EQ.items():
        p = _p_equiv_normal(z, se, delta)
        out[f"p_eq_{tag}"] = p
        out["eq_claim" if tag == "02" else f"eq_claim_{tag}"] = _flag(dc.leq(p, ALPHA))
    out["eq_claim_a3"] = _flag(dc.leq(out["p_eq_02"], ALPHA / 3))
    return out


def _z_truth(truth: float) -> float:
    return math.nan if math.isnan(truth) else float(np.arctanh(truth))


def _naive_base(xf, yf, truth: float) -> tuple[dict, float, float]:
    """(status, truth, n_xy, rhohat, z_hat, se_z of the Spearman statistic; z; its analytic SE)."""
    r, n = spearman(xf, yf)
    ok = math.isfinite(r) and n > 3
    z = float(fisher_z(r)) if ok else math.nan
    se = math.sqrt(float(fisher_z_var(n, "fieller"))) if ok else math.nan
    base = {"status": OK if ok else NO_RHOHAT, "truth": _f(truth), "n_xy": float(n), "rhohat": _f(r), "z_hat": z,
            "se_z": se}
    return base, z, se


def n1_n2(xf, yf, truth: float = math.nan) -> tuple[dict, dict]:
    """The rows of N1 and N2 from the full-data scores ``xf``, ``yf`` (n,).

    r = the Spearman correlation (average ranks) over the n edges with both scores, z = fisher_z(r) and SE =
    sqrt(1.06 / (n - 3)).  N1: p = 2 Phi(-|z| / SE), ``assoc_claim`` when p <= 0.05 and ``orthogonal`` when
    p > 0.05, the limits z +- 1.96 SE and ``covered`` (they contain atanh(truth)).  N2: the TOST on the same z
    and SE, p_E = max(Phi((z - a) / SE), Phi(-(z + a) / SE)) with a = atanh(Delta), at Delta 0.1, 0.2 and 0.3,
    claims at level alpha and, for Delta = 0.2, at alpha / 3; the limits z +- 1.645 SE are stored next to them."""
    base, z, se = _naive_base(xf, yf, truth)
    tests = _normal_tests(z, se, _z_truth(truth))
    orth = None if tests["assoc_claim"] is None else 1 - tests["assoc_claim"]
    return row("N1", base, tests, orthogonal=orth), row("N2", base, tests)


def _multinomial_uniform(rng: np.random.Generator, k: int, B: int) -> np.ndarray:
    """``B`` draws of Multinomial(k; uniform over k units) as counts (k, B): k unit indices drawn uniformly per
    draw (one call ``rng.integers(0, k, size=(B, k))``) and counted."""
    idx = rng.integers(0, k, size=(B, k))
    idx += np.arange(B, dtype=idx.dtype)[:, None] * k
    return np.ascontiguousarray(np.bincount(idx.ravel(), minlength=B * k).reshape(B, k).T, dtype=np.int64)


def draw_pigeonhole(rng: np.random.Generator, n_T: int, n_G: int, B: int) -> tuple[np.ndarray, np.ndarray]:
    """``B`` TF x target multinomial reweightings: TF weights Multinomial(n_T; uniform) and target weights
    Multinomial(n_G; uniform), as int64 arrays (n_T, B) and (n_G, B).  Order of the draws: the TF weights of all B
    reweightings (one call of the generator), then the target weights of all B (one call)."""
    w_tf = _multinomial_uniform(rng, int(n_T), int(B))
    w_tg = _multinomial_uniform(rng, int(n_G), int(B))
    return w_tf, w_tg


def n3(xf, yf, tf, tg, n_T: int, n_G: int, rng: np.random.Generator, truth: float = math.nan,
       B: int = B_N3) -> dict:
    """The row of N3: the z of N1 with the pigeonhole SE.

    z*_b = fisher_z of the w-weighted Pearson correlation of the rank-inverse-normal full-data scores (transformed
    once, without weights) under reweighting b of :func:`draw_pigeonhole`, b = 1..B; ``se_z`` = the SD of the z*
    that are defined (divisor their number - 1; ``B_kept`` says how many).  Then the limits z +- 1.96 SE,
    ``covered``, the association p-value and the TOSTs as for N2.  No donor is resampled and nothing is
    cross-fitted or disattenuated."""
    base, z, _ = _naive_base(xf, yf, truth)
    w_tf, w_tg = draw_pigeonhole(rng, n_T, n_G, B)
    r_star = est.pearson(est.rin(np.asarray(xf, dtype=float)), est.rin(np.asarray(yf, dtype=float)),
                         edge_weights(w_tf, w_tg, tf, tg), crossed=True)
    z_star = fisher_z(np.atleast_1d(r_star))
    z_star = z_star[np.isfinite(z_star)]
    se = float(np.std(z_star, ddof=1)) if z_star.size >= 2 else math.nan
    base["se_z"] = se
    return row("N3", base, _normal_tests(z, se, _z_truth(truth)), B=int(B), B_kept=int(z_star.size))


# ----------------------------------------------------------------------------
# Method of moments
# ----------------------------------------------------------------------------


def mom(xf, yf, x1, x2, y1, y2, truth: float = math.nan) -> dict:
    """The row of MoM: ``estimator.method_of_moments`` on the raw full-data scores (n,) and the raw half-scores
    (n, R) of the splits.  ``rhohat`` is the estimate as it comes (it can leave [-1, 1]); ``z_hat`` =
    fisher_z(rhohat) with its clip at 0.999 and ``clipped`` says whether the clip acted; ``cov``, ``var_x`` and
    ``var_y`` are the three corrected moments and ``n_xy`` the edges used."""
    m = est.method_of_moments(xf, yf, x1, x2, y1, y2)
    ok = math.isfinite(m.rho)
    return row("MoM", status=OK if ok else NO_RHOHAT, truth=_f(truth), rhohat=_f(m.rho),
               z_hat=float(fisher_z(m.rho)) if ok else math.nan,
               clipped=_flag(abs(m.rho) > est.CLIP) if ok else None, cov=_f(m.cov), var_x=_f(m.var_x),
               var_y=_f(m.var_y), n_xy=float(m.n_edges))

