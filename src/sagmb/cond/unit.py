"""C1 unit values: the grouped jackknife variance of a label-block z, the unit statistic and the donor-state value.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``cond.unit_variance``: grouped delete-a-group jackknife with G = 20 groups; the block's in-cap cells are
  allocated to the groups by a seeded random permutation (group sizes differ by at most 1; one allocation for every
  edge and scale of the block); in each reduced sample the statistic is recomputed from scratch;
  v = ((G - 1) / G) sum_g (zeta_(-g) - zeta_(.))^2 with zeta_(.) the mean of the delete-group values; floor
  1 / (n - 3); an undefined delete-group value is dropped, and then v = ((G - 1)^2 / (G (G' - 1))) sum over the G'
  defined groups of (zeta_(-g) - zeta_(.)')^2 (the variance of the G' defined pseudo-values divided by G); the
  block-edge-scale is then flagged; with G' < 10 the block is ineligible for that edge and scale.
* ``cond.streams_and_resampling``: the caller draws the allocation on the jackknife stream of the block
  (:func:`jackknife_groups` makes one draw, ``rng.permutation(n_cells)``); a sub-block deals its cells in the order
  of its block's permutation to the 20 groups in turn and uses no new stream (:func:`subblock_groups`).
* ``cond.unit_statistic``: zeta_r = sum_l w_l zeta_rl over the eligible label blocks of the unit,
  w_l = n_qc,l / sum_l' n_qc,l' (QC cells), v_r = sum_l w_l^2 v_rl.
* ``cond.donor_state_value``, ``shared.tissue_weights``: equal weights per tissue, zeta_jk = (1 / T_jk) sum_t zeta_r
  and v_jk = sum_t v_r / T_jk^2; sensitivity: fixed effect, w_r = 1 / v_r.
* ``cond.diagnostics`` (D-var), ``shared.fisher_z_variance``: the estimates compared with the grouped jackknife,
  1 / (n - 3), 1.06 / (n - 3) and Bonett-Wright (1 + r^2 / 2) / (n - 3) (:func:`other_variances`), and the
  jackknife before its floor (``BlockZ.v_raw``).

On scales L and L2 the rule R-hat >= 0.1 of ``cond.scales`` is applied to the full block only: a delete-group
value is undefined when it cannot be computed (a gene without variance or with V-hat <= 0 in the reduced sample).

:func:`block_z` is the entry point.  One edge on scales O, D and L takes a compiled route
(``stats.pair_r_deleted`` and the kernel below; :func:`pair_z` is the same without the containers); any other call
takes the numpy route, which recomputes ``stats.block_r_scales`` on each reduced sample and is the reference.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numba import njit

from sagmb.common import fisher_z_var
from sagmb.cond import stats as S

G = 20                        # groups of the delete-a-group jackknife
G_MIN = 10                    # fewer defined delete-group values: ineligible for that edge and scale
KERNEL_SCALES = ("O", "D", "L")
Z, V, V_RAW, ELIGIBLE, FLAGGED, N_DEFINED = range(6)          # columns of pair_z
_KERNEL_CLIPS = np.array([S.CLIP[s] for s in KERNEL_SCALES])


# ----------------------------------------------------------------------------
# Allocation of cells to groups
# ----------------------------------------------------------------------------


def jackknife_permutation(n_cells: int, rng: np.random.Generator) -> np.ndarray:
    """The seeded random permutation of a block's in-cap cells: ``perm[i]`` is the cell dealt i-th.

    ``rng`` is the generator of the block's jackknife stream; this is its only draw, so the permutation can be
    drawn again from the stream label (for the sub-blocks of the block).
    """
    if n_cells < G:
        raise ValueError(f"the grouped jackknife needs at least {G} cells, not {n_cells}")
    return rng.permutation(n_cells)


def deal(n_cells: int) -> np.ndarray:
    """Groups of ``n_cells`` cells dealt to the G groups in turn: 0, 1, ..., G - 1, 0, 1, ..."""
    return np.arange(n_cells, dtype=np.int64) % G


def jackknife_groups(n_cells: int, rng: np.random.Generator) -> np.ndarray:
    """Group 0..G-1 of every in-cap cell of a block: the cells are dealt to the groups in turn in the order of a
    seeded random permutation, so the group sizes differ by at most 1.  One allocation serves every edge and scale
    of the block."""
    groups = np.empty(n_cells, dtype=np.int64)
    groups[jackknife_permutation(n_cells, rng)] = deal(n_cells)
    return groups


def subblock_groups(perm: np.ndarray, cells) -> np.ndarray:
    """Groups of a sub-block (a 10X run or a half of a block), aligned with ``cells`` (indices into the block).

    The sub-block deals its cells, in the order of the block's permutation ``perm``, to the G groups in turn; its
    group sizes differ by at most 1 and no new stream is used (``cond.streams_and_resampling``).
    """
    perm = np.asarray(perm)
    cells = np.asarray(cells)
    position = np.empty(len(perm), dtype=np.int64)
    position[perm] = np.arange(len(perm))
    groups = np.empty(len(cells), dtype=np.int64)
    groups[np.argsort(position[cells], kind="stable")] = deal(len(cells))
    return groups


# ----------------------------------------------------------------------------
# Grouped jackknife
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class BlockZ:
    """Fisher z of the edges of one block on one scale with its grouped jackknife variance, arrays (n_edges,).

    ``z``: atanh of the clipped block statistic, NaN where it is undefined (on L: also where the block fails
    V-hat > 0 and R-hat >= 0.1 for a gene); ``v``: the jackknife variance with its floor 1 / (n - 3); ``v_raw``:
    the same before the floor; ``n_defined``: G', the number of defined delete-group values; ``flagged``: the
    statistic is defined and G' < G; ``eligible``: the statistic is defined and G' >= 10.  ``v`` and ``v_raw`` are
    NaN where ``z`` is, and where G' < 2.
    """
    z: np.ndarray
    v: np.ndarray
    v_raw: np.ndarray
    eligible: np.ndarray
    flagged: np.ndarray
    n_defined: np.ndarray


def jackknife_variance(z_del, n_cells: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(v, v_raw, n_defined)`` from the delete-group values ``z_del`` (G, ...), NaN marking an undefined value.

    v_raw = ((G - 1)^2 / (G (G' - 1))) sum over the G' defined groups of (z_(-g) - their mean)^2, which is
    ((G - 1) / G) sum_g (z_(-g) - z_(.))^2 at G' = G; v = max(v_raw, 1 / (n_cells - 3)); both NaN at G' < 2.
    """
    z_del = np.asarray(z_del, dtype=float)
    if z_del.shape[0] != G:
        raise ValueError(f"z_del needs one row per group ({G}), not {z_del.shape[0]}")
    if n_cells <= 3:
        raise ValueError("the floor 1 / (n - 3) needs n > 3")
    defined = ~np.isnan(z_del)
    gp = defined.sum(axis=0)
    mean = np.where(defined, z_del, 0.0).sum(axis=0) / np.maximum(gp, 1)
    ss = np.where(defined, (z_del - mean) ** 2, 0.0).sum(axis=0)
    v_raw = np.where(gp >= 2, (G - 1) ** 2 / (G * np.maximum(gp - 1, 1)) * ss, np.nan)
    return np.maximum(v_raw, 1.0 / (n_cells - 3.0)), v_raw, gp


def jackknife(z, z_del, n_cells: int) -> BlockZ:
    """The :class:`BlockZ` of block statistics ``z`` (n_edges,) and their delete-group values ``z_del``
    (G, n_edges), NaN marking an undefined value; ``n_cells`` is the number of in-cap cells of the block."""
    z = np.asarray(z, dtype=float)
    v, v_raw, gp = jackknife_variance(z_del, n_cells)
    has = ~np.isnan(z)
    return BlockZ(z=z, v=np.where(has, v, np.nan), v_raw=np.where(has, v_raw, np.nan), eligible=has & (gp >= G_MIN),
                  flagged=has & (gp < G), n_defined=gp)


@njit(cache=True)
def _jackknife_kernel(r, clips, n_cells, n_groups, g_min):
    """Rows of ``r``: one scale each, column 0 the block statistic and columns 1.. its delete-group values (NaN =
    undefined).  Returns (n_scales, 6): z, v, v_raw, eligible, flagged, n_defined, as :func:`jackknife` gives them."""
    out = np.full((r.shape[0], 6), np.nan)
    floor = 1.0 / (n_cells - 3.0)
    zd = np.empty(n_groups)
    for s in range(r.shape[0]):
        c = clips[s]
        gp = 0
        total = 0.0
        for g in range(n_groups):
            x = r[s, g + 1]
            if not np.isnan(x):
                zd[gp] = np.arctanh(min(max(x, -c), c))
                total += zd[gp]
                gp += 1
        has = not np.isnan(r[s, 0])
        if has:
            out[s, 0] = np.arctanh(min(max(r[s, 0], -c), c))
            if gp >= 2:
                mean = total / gp
                ss = 0.0
                for j in range(gp):
                    ss += (zd[j] - mean) ** 2
                v_raw = (n_groups - 1) ** 2 / (n_groups * (gp - 1)) * ss
                out[s, 1] = max(v_raw, floor)
                out[s, 2] = v_raw
        out[s, 3] = 1.0 if has and gp >= g_min else 0.0
        out[s, 4] = 1.0 if has and gp < n_groups else 0.0
        out[s, 5] = gp
    return out


def pair_z(ya, yb, lib, groups, raw_a=None, raw_b=None, lib_raw=None, do_d: bool = True,
           do_l: bool = True) -> np.ndarray:
    """The compiled route for one pair: array (3, 6), rows O, D, L and columns ``Z``, ``V``, ``V_RAW``,
    ``ELIGIBLE``, ``FLAGGED``, ``N_DEFINED`` (the fields of :class:`BlockZ`; flags as 0.0 or 1.0).

    Arguments as ``stats.pair_r_deleted``; the row of a scale that is not asked for (``do_d``, ``do_l``) is
    undefined (z NaN, not eligible).  For the hot loop of the simulation, which needs no containers.
    """
    if len(lib) <= 3:
        raise ValueError("the floor 1 / (n - 3) needs n > 3")
    r, r_hat = S.pair_r_deleted(ya, yb, lib, groups, G, raw_a, raw_b, lib_raw, do_d, do_l)
    if do_l and not (r_hat[0] >= S.R_HAT_MIN and r_hat[1] >= S.R_HAT_MIN):
        r[2, 0] = np.nan                                 # the block is not eligible on scale L
    return _jackknife_kernel(r, _KERNEL_CLIPS, len(lib), G, G_MIN)


def delete_group_z(block: S.Block, edges, scales: Sequence[str], groups) -> dict[str, np.ndarray]:
    """``{scale: z_del}``, arrays (G, n_edges): the Fisher z of every edge recomputed from scratch on each sample
    without one group (``stats.block_r_scales`` with ``cells``), NaN where it cannot be computed."""
    groups = np.asarray(groups)
    n_edges = len(S._edges(edges))
    out = {s: np.full((G, n_edges), np.nan) for s in scales}
    for g in range(G):
        res = S.block_r_scales(block, edges, scales, cells=np.flatnonzero(groups != g), rhat_rule=False)
        for s in scales:
            out[s][g] = S.fisher_z(res[s][0], s)
    return out


def block_z(block: S.Block, edges, scales: Sequence[str], groups, compiled: bool | None = None) -> dict[str, BlockZ]:
    """``{scale: BlockZ}`` of the edges of one label block: Fisher z and grouped jackknife variance.

    ``edges``: int array (n_edges, 2) of gene rows of the block; ``groups``: the group 0..19 of every in-cap cell
    (:func:`jackknife_groups`), one allocation for every edge and scale.  ``compiled``: None takes the compiled
    route when it applies (one edge, scales among O, D and L), False forces the numpy route, True requires the
    compiled one.
    """
    edges = S._edges(edges)
    scales = tuple(scales)
    groups = np.asarray(groups)
    if groups.shape != (block.n_cells,):
        raise ValueError(f"groups must give the group of each of the {block.n_cells} cells")
    fits = len(edges) == 1 and all(s in KERNEL_SCALES for s in scales)
    if compiled and not fits:
        raise ValueError("the compiled route takes one edge and scales among O, D and L")
    if fits and compiled is not False:
        a, b = edges[0]
        raw = block.raw_counts
        out = pair_z(block.counts[a], block.counts[b], block.lib, groups, raw[a], raw[b], block.raw_lib,
                     "D" in scales, "L" in scales)
        flags = out[:, ELIGIBLE:FLAGGED + 1] > 0
        n_defined = out[:, N_DEFINED].astype(np.int64)
        res = {}
        for s in scales:
            k = KERNEL_SCALES.index(s)
            res[s] = BlockZ(z=out[k, Z:Z + 1], v=out[k, V:V + 1], v_raw=out[k, V_RAW:V_RAW + 1],
                            eligible=flags[k, 0:1], flagged=flags[k, 1:2], n_defined=n_defined[k:k + 1])
        return res
    if groups.min() < 0 or groups.max() >= G:
        raise ValueError(f"groups must lie in 0..{G - 1}")
    full = S.block_r_scales(block, edges, scales)
    z_del = delete_group_z(block, edges, scales, groups)
    return {s: jackknife(S.fisher_z(full[s][0], s), z_del[s], block.n_cells) for s in scales}


# ----------------------------------------------------------------------------
# Analytic variance estimates (D-var), unit statistic, donor-state value
# ----------------------------------------------------------------------------


def other_variances(r, n) -> dict[str, np.ndarray]:
    """The analytic variance estimates of atanh(r) that D-var compares with the grouped jackknife:
    ``inv_n3`` = 1 / (n - 3), ``fieller`` = 1.06 / (n - 3), ``bonett_wright`` = (1 + r^2 / 2) / (n - 3).

    ``r`` is the block correlation as it enters z, that is after the clip of its scale (tanh(z)); on O and D the
    clip never binds in practice, on L the unclipped moment estimate can exceed 1.  ``n``: in-cap cells.
    """
    r, n = np.broadcast_arrays(np.asarray(r, dtype=float), np.asarray(n, dtype=float))
    return {"inv_n3": fisher_z_var(n, "pearson"), "fieller": fisher_z_var(n, "fieller"),
            "bonett_wright": fisher_z_var(n, "bonett_wright", r=r)}


def _eligible(value: np.ndarray, variance: np.ndarray, eligible) -> np.ndarray:
    ok = ~(np.isnan(value) | np.isnan(variance))
    return ok if eligible is None else ok & np.asarray(eligible, dtype=bool)


def unit_statistic(z_l, v_l, n_qc_l, eligible=None) -> tuple[np.ndarray, np.ndarray]:
    """``(zeta_r, v_r)`` of a unit (donor, tissue, state) from its source-label blocks.

    ``z_l``, ``v_l``: (n_blocks,) or (n_blocks, ...) with one trailing entry per edge; ``n_qc_l`` (n_blocks,): QC
    cells of each label block (not in-cap cells).  A block enters an edge when its z and v are not NaN (and
    ``eligible``, when given, is True): zeta_r = sum_l w_l z_l and v_r = sum_l w_l^2 v_l with w_l = n_qc,l / the sum
    of n_qc over the entering blocks; a unit with one such block takes that block's values; NaN without any.
    """
    z = np.asarray(z_l, dtype=float)
    v = np.asarray(v_l, dtype=float)
    ok = _eligible(z, v, eligible)
    w = np.asarray(n_qc_l, dtype=float).reshape((-1,) + (1,) * (z.ndim - 1)) * ok
    total = w.sum(axis=0)
    w = w / np.where(total > 0, total, 1.0)
    zeta = np.where(total > 0, (w * np.where(ok, z, 0.0)).sum(axis=0), np.nan)
    var = np.where(total > 0, (w ** 2 * np.where(ok, v, 0.0)).sum(axis=0), np.nan)
    return zeta[()], var[()]


def donor_state_value(zeta_r, v_r, how: str = "equal", eligible=None) -> tuple[np.ndarray, np.ndarray]:
    """``(zeta_jk, v_jk)`` of a donor and state from the donor's units (tissues) of that state.

    ``zeta_r``, ``v_r``: (n_units,) or (n_units, ...); a unit enters when its values are not NaN (and ``eligible``,
    when given, is True); T_jk is the number of entering units.  ``how="equal"`` (``shared.tissue_weights``):
    zeta_jk = sum_t zeta_r / T_jk and v_jk = sum_t v_r / T_jk^2; ``how="fixed"`` (the sensitivity): w_r = 1 / v_r,
    zeta_jk = sum_t w_r zeta_r / sum_t w_r and v_jk = 1 / sum_t w_r.  NaN without any entering unit.
    """
    zeta = np.asarray(zeta_r, dtype=float)
    v = np.asarray(v_r, dtype=float)
    ok = _eligible(zeta, v, eligible)
    if how == "equal":
        w = ok.astype(float)
    elif how == "fixed":
        w = ok / np.where(ok, v, 1.0)
    else:
        raise ValueError(f"how must be 'equal' or 'fixed', not {how!r}")
    total = w.sum(axis=0)
    safe = np.where(total > 0, total, 1.0)
    value = np.where(total > 0, (w * np.where(ok, zeta, 0.0)).sum(axis=0) / safe, np.nan)
    var = np.where(total > 0, (w ** 2 * np.where(ok, v, 0.0)).sum(axis=0) / safe ** 2, np.nan)
    return value[()], var[()]
