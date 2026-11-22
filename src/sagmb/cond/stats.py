"""C1 within-block statistics of a gene pair on the scales O, D, L and L2, and the Fisher z of each scale.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``cond.scales``: scale O = Pearson correlation of the midranks of x_a and x_b, x = log1p(1e4 Y / lib) of the
  decontX counts; scale D = Pearson correlation of each gene's midrank residuals after least-squares regression on
  (1, log lib) within the block; scale L, from raw counts: y~ = Y / s with s = lib_raw / its block median,
  C-hat = cov(y~_a, y~_b), V-hat_g = var(y~_g) - mean(Y_g / s^2), R-hat_g = V-hat_g / var(y~_g) and
  r^L = C-hat / sqrt(V-hat_a V-hat_b), defined only when V-hat > 0 and R-hat >= 0.1 for both genes; L2 =
  log(1 + C-hat / (ybar_a ybar_b)) / sqrt(log(1 + V-hat_a / ybar_a^2) log(1 + V-hat_b / ybar_b^2)) under the same
  eligibility; Fisher z = atanh(clip(r)) with |r| clipped at 0.999 on O and D and at 0.99 on L and L2; sample
  (co)variances with divisor n - 1.
* ``cond.eligibility``: the scale-L rule (V-hat > 0 and R-hat >= 0.1 for both genes in the label block, raw
  counts) and, through :func:`detected`, the rule ``shared.block_gene_detection`` of a gene in a block.
* ``shared.counts_log_scale``, ``shared.log_transform``, ``shared.counts_scale_L``: decontX counts with
  lib_decontx_nondom on O and D, raw counts with lib_raw_nondom on L and L2.
* ``shared.corr_method``: the Spearman correlation is the Pearson correlation of midranks (average ranks for ties;
  the zeros of a gene form one tie block); ties are never broken by jitter.

A :class:`Block` holds the in-cap cells of one label block (donor x tissue x state x source label).  Two
implementations give the same numbers:

* :func:`block_r` and :func:`block_r_scales` (numpy and scipy): any number of edges of one block; the midranks,
  residuals and moments of a gene are computed once and shared by its edges.  This is the reference.
* :func:`pair_r_deleted` (compiled, serial): one pair on O, D and L, on the full sample and on each sample that
  leaves one group of cells out, for the grouped jackknife of ``cond.unit_variance``.  The midranks of a reduced
  sample come from the tie runs of the full sample and the group counts of each run, which gives the midranks that
  re-ranking the reduced sample gives; the regression of D and the moments of L are accumulated over the cells of
  the reduced sample.  The size-factor reference (the median) cancels in r^L and in R-hat and is left out there.

A statistic that does not exist is returned as NaN with ``defined`` False: on O a gene whose cells all share one
value; on D also a gene whose midrank residuals have no variance; on L and L2 a gene with V-hat <= 0 or, when the
reliability rule is applied, R-hat < 0.1; on L2 also a non-positive argument of the logarithm of the numerator.
V-hat is exactly 0 for a gene whose only non-zero cell has count 1, so V-hat > 0 is tested as
V-hat > 1e-12 var(y~) and rounding does not decide it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numba import njit
from scipy.stats import rankdata

from sagmb.common import PRESPECIFIED

SCALES = ("O", "D", "L", "L2")
CLIP = {"O": 0.999, "D": 0.999, "L": 0.99, "L2": 0.99}
R_HAT_MIN = 0.1                # cond.scales: R-hat >= 0.1 for both genes on L and L2
LOG_SCALE = 1e4                # shared.log_transform: log1p(1e4 Y / lib)
DETECTION = PRESPECIFIED["shared"]["block_gene_detection"]
RESID_TOL = 1e-12              # scale D: a residual sum of squares at or below this share of the midrank sum of
#                                squares counts as no variance (the midranks are a linear function of log lib)
V_HAT_TOL = 1e-12              # scales L, L2: V-hat counts as positive above this share of var(y~), so that a V-hat
#                                that is exactly 0 (one non-zero cell with count 1) is not decided by rounding
_CHUNK = 4096                  # edges per chunk of the edge-wise products (bounds the memory of the many-edge path)


def fisher_z(r, scale: str):
    """Fisher z of ``cond.scales``: atanh of ``r`` clipped to [-c, c], c = 0.999 on O and D, 0.99 on L and L2.

    NaN (an undefined statistic) stays NaN.
    """
    c = CLIP[scale]
    return np.arctanh(np.clip(np.asarray(r, dtype=float), -c, c))


@dataclass(frozen=True)
class Block:
    """The in-cap cells of one label block.

    ``counts`` (n_genes, n_cells): decontX counts; ``raw`` (n_genes, n_cells): raw counts, or None when they equal
    ``counts``; ``lib`` (n_cells,): lib_decontx_nondom; ``lib_raw`` (n_cells,): lib_raw_nondom, or None when it
    equals ``lib``.  Counts are non-negative and libraries positive; the arrays are not copied.
    """
    counts: np.ndarray
    raw: np.ndarray | None = None
    lib: np.ndarray | None = None
    lib_raw: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.lib is None:
            raise ValueError("Block needs lib (lib_decontx_nondom of its cells)")
        shape = np.shape(self.counts)
        if len(shape) != 2 or np.shape(self.lib) != (shape[1],):
            raise ValueError("Block needs counts (n_genes, n_cells) and lib (n_cells,)")
        if self.raw is not None and np.shape(self.raw) != shape:
            raise ValueError("raw must have the shape of counts")
        if self.lib_raw is not None and np.shape(self.lib_raw) != (shape[1],):
            raise ValueError("lib_raw must have the shape of lib")

    @property
    def n_cells(self) -> int:
        return int(np.shape(self.counts)[1])

    @property
    def raw_counts(self) -> np.ndarray:
        return self.counts if self.raw is None else self.raw

    @property
    def raw_lib(self) -> np.ndarray:
        return self.lib if self.lib_raw is None else self.lib_raw


def detected(block: Block, genes=None) -> np.ndarray:
    """Per gene: it passes ``shared.block_gene_detection`` on the in-cap decontX counts of the block (at least
    ``min_nonzero`` cells with a count above 0 and at least ``min_fraction`` of the cells)."""
    y = np.asarray(block.counts) if genes is None else np.asarray(block.counts)[np.asarray(genes)]
    nz = (y > 0).sum(axis=1)
    return (nz >= DETECTION["min_nonzero"]) & (nz >= DETECTION["min_fraction"] * block.n_cells)


# ----------------------------------------------------------------------------
# Reference implementation (numpy, scipy): any number of edges, shared gene quantities
# ----------------------------------------------------------------------------


def _edges(edges) -> np.ndarray:
    e = np.asarray(edges, dtype=np.int64)
    if e.ndim == 1 and e.size == 2:
        e = e.reshape(1, 2)
    if e.ndim != 2 or e.shape[1] != 2:
        raise ValueError("edges must be an int array (n_edges, 2) of gene row indices")
    return e


def _sample(values: np.ndarray, lib: np.ndarray, genes: np.ndarray, cells) -> tuple[np.ndarray, np.ndarray]:
    """Rows ``genes`` and the cells of the sample (all cells when ``cells`` is None), as float arrays."""
    values, lib = np.asarray(values), np.asarray(lib)
    if cells is None:
        return values[genes].astype(float, copy=False), lib.astype(float, copy=False)
    cells = np.asarray(cells)
    return values[genes][:, cells].astype(float, copy=False), lib[cells].astype(float, copy=False)


def _edge_dot(a: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    """sum_i a[ia[e], i] a[ib[e], i] per edge e."""
    out = np.empty(len(ia))
    for lo in range(0, len(ia), _CHUNK):
        sl = slice(lo, lo + _CHUNK)
        out[sl] = np.einsum("ij,ij->i", a[ia[sl]], a[ib[sl]])
    return out


def _ratio(num: np.ndarray, den2: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """num / sqrt(den2) where ``ok``, NaN elsewhere."""
    return np.where(ok, num / np.sqrt(np.where(ok, den2, 1.0)), np.nan)


def _l_moments(raw: np.ndarray, lib_raw: np.ndarray) -> tuple[np.ndarray, ...]:
    """Scale-L moments of the rows of ``raw`` in one sample: ybar, the centred y~, V-hat and R-hat.

    y~ = Y / s with s = lib_raw / median(lib_raw) of the sample; var with divisor n - 1; V-hat = var(y~) -
    mean(Y / s^2); R-hat = V-hat / var(y~), NaN for a gene without variance.
    """
    m = raw.shape[1]
    s = lib_raw / np.median(lib_raw)
    yt = raw / s
    ybar = yt.mean(axis=1)
    yc = yt - ybar[:, None]
    var = (yc * yc).sum(axis=1) / (m - 1)
    v_hat = var - (raw / s ** 2).mean(axis=1)
    r_hat = np.where(var > 0, v_hat / np.where(var > 0, var, 1.0), np.nan)
    return ybar, yc, v_hat, r_hat


def block_r_scales(block: Block, edges, scales: Sequence[str], cells=None, *,
                   rhat_rule: bool = True) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """``{scale: (r, defined)}`` of the edges of one block, arrays (n_edges,), for several scales at once.

    ``cells``: index array of a reduced sample.  Everything is then computed from scratch on these cells: the
    midranks are those of the reduced sample, the regression of D is refitted, and the size factors (with the
    median of the reduced sample) and moments of L and L2 are recomputed.  ``rhat_rule=False`` leaves out the rule
    R-hat >= 0.1 of L and L2, so that the statistic is returned wherever it can be computed (V-hat > 0 for both
    genes); the delete-group values of the grouped jackknife use it.  ``r`` is NaN where ``defined`` is False and
    is not clipped.
    """
    edges = _edges(edges)
    scales = tuple(scales)
    unknown = [s for s in scales if s not in SCALES]
    if unknown:
        raise ValueError(f"unknown scale(s) {unknown}; scales are {SCALES}")
    genes, inv = np.unique(edges, return_inverse=True)
    ia, ib = inv.reshape(edges.shape).T
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if "O" in scales or "D" in scales:
        y, lib = _sample(block.counts, block.lib, genes, cells)
        m = y.shape[1]
        ranks = rankdata(np.log1p(LOG_SCALE * y / lib), method="average", axis=1) if len(genes) else y
        rc = ranks - 0.5 * (m + 1)                       # the mean of m midranks is (m + 1) / 2
        ss = (rc * rc).sum(axis=1)
        if "O" in scales:
            ok = (ss > 0)[ia] & (ss > 0)[ib]
            out["O"] = _ratio(_edge_dot(rc, ia, ib), ss[ia] * ss[ib], ok), ok
        if "D" in scales:
            lc = np.log(lib)
            lc = lc - lc.mean()
            sll = float(lc @ lc)
            slope = (rc @ lc) / sll if sll > 0 else np.zeros(len(genes))   # constant log lib: minimum-norm fit
            res = rc - slope[:, None] * lc[None, :]
            sse = (res * res).sum(axis=1)
            ok_g = (ss > 0) & (sse > RESID_TOL * ss)
            ok = ok_g[ia] & ok_g[ib]
            out["D"] = _ratio(_edge_dot(res, ia, ib), sse[ia] * sse[ib], ok), ok
    if "L" in scales or "L2" in scales:
        raw, lib_raw = _sample(block.raw_counts, block.raw_lib, genes, cells)
        m = raw.shape[1]
        ybar, yc, v_hat, r_hat = _l_moments(raw, lib_raw)
        ok_g = r_hat >= R_HAT_MIN if rhat_rule else r_hat > V_HAT_TOL       # R-hat > 0 is V-hat > 0
        ok = ok_g[ia] & ok_g[ib]
        c_hat = _edge_dot(yc, ia, ib) / (m - 1)
        if "L" in scales:
            out["L"] = _ratio(c_hat, v_hat[ia] * v_hat[ib], ok), ok
        if "L2" in scales:
            mm = np.where(ok, ybar[ia] * ybar[ib], 1.0)
            ok2 = ok & (1.0 + c_hat / mm > 0)             # the logarithm of the numerator exists
            num = np.log1p(np.where(ok2, c_hat / mm, 0.0))
            lv = np.log1p(np.where(ok_g, v_hat, 1.0) / np.where(ok_g, ybar, 1.0) ** 2)
            out["L2"] = _ratio(num, lv[ia] * lv[ib], ok2), ok2
    return {s: out[s] for s in scales}


def block_r(block: Block, edges, scale: str, cells=None, *, rhat_rule: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """``(r, defined)`` of the edges of one block on one scale, arrays (n_edges,); see :func:`block_r_scales`."""
    return block_r_scales(block, edges, (scale,), cells, rhat_rule=rhat_rule)[scale]


def l_quantities(block: Block, genes, cells=None) -> tuple[np.ndarray, np.ndarray]:
    """``(v_hat, r_hat)`` per gene of ``genes`` on the raw counts of the block (or of the sample ``cells``).

    V-hat is on the scale of y~ = Y / s, s = lib_raw / its median over the sample; R-hat does not depend on that
    reference and is NaN for a gene without variance.  A gene is eligible on L and L2 when V-hat > 0 and
    R-hat >= 0.1.
    """
    raw, lib_raw = _sample(block.raw_counts, block.raw_lib, np.atleast_1d(np.asarray(genes, dtype=np.int64)), cells)
    _, _, v_hat, r_hat = _l_moments(raw, lib_raw)
    return v_hat, r_hat


# ----------------------------------------------------------------------------
# Compiled path: one pair, the full sample and every delete-group sample
# ----------------------------------------------------------------------------


@njit(cache=True)
def _tie_runs(x, run):
    """Write the tie-run index of every cell to ``run`` (runs numbered in increasing order of x; equal values share
    a run) and return the number of runs.  The cells at the minimum (the zeros of a gene) are run 0 and are not
    sorted."""
    n = x.shape[0]
    lowest = x[0]
    for i in range(1, n):
        if x[i] < lowest:
            lowest = x[i]
    rest = np.empty(n, np.int64)
    k = 0
    for i in range(n):
        if x[i] == lowest:
            run[i] = 0
        else:
            rest[k] = i
            k += 1
    if k == 0:
        return 1
    vals = np.empty(k)
    for j in range(k):
        vals[j] = x[rest[j]]
    order = np.argsort(vals)
    u = 1
    prev = vals[order[0]]
    run[rest[order[0]]] = 1
    for p in range(1, k):
        v = vals[order[p]]
        if v != prev:
            u += 1
            prev = v
        run[rest[order[p]]] = u
    return u + 1


@njit(cache=True)
def _centred_midranks(size, count, g, m, mid):
    """Midrank minus (m + 1) / 2 of each tie run in the sample without group ``g`` (``g`` < 0: the full sample),
    written to ``mid``; returns the number of runs that keep a cell.  Half-integers, hence exact."""
    half = 0.5 * (m + 1)
    below = 0
    kept = 0
    for u in range(size.shape[0]):
        c = size[u]
        if g >= 0:
            c -= count[u, g]
        if c > 0:
            kept += 1
        mid[u] = below + 0.5 * (c + 1) - half
        below += c
    return kept


@njit(cache=True)
def _pair_deleted_kernel(ya, yb, lib, ra, rb, lib_raw, groups, n_groups, do_d, do_l):
    n = ya.shape[0]
    r = np.full((3, n_groups + 1), np.nan)
    r_hat = np.full(2, np.nan)
    # tie runs of x = log1p(1e4 Y / lib) in the full sample, and the cells of each run per group
    xa = np.empty(n)
    xb = np.empty(n)
    for i in range(n):
        xa[i] = np.log1p(LOG_SCALE * ya[i] / lib[i])
        xb[i] = np.log1p(LOG_SCALE * yb[i] / lib[i])
    run_a = np.empty(n, np.int64)
    run_b = np.empty(n, np.int64)
    n_a = _tie_runs(xa, run_a)
    n_b = _tie_runs(xb, run_b)
    size_a = np.zeros(n_a, np.int64)
    size_b = np.zeros(n_b, np.int64)
    count_a = np.zeros((n_a, n_groups), np.int64)
    count_b = np.zeros((n_b, n_groups), np.int64)
    group_size = np.zeros(n_groups, np.int64)
    for i in range(n):
        g = groups[i]
        if g < 0 or g >= n_groups:
            raise ValueError("groups must lie in 0..n_groups-1")
        group_size[g] += 1
        size_a[run_a[i]] += 1
        size_b[run_b[i]] += 1
        count_a[run_a[i], g] += 1
        count_b[run_b[i], g] += 1
    mid_a = np.empty(n_a)
    mid_b = np.empty(n_b)
    # per-cell terms that do not depend on the sample: log lib (centred at the full-sample mean for accuracy),
    # Y / lib_raw and Y / lib_raw^2 (not centred, so that a gene that is 0 in a sample has variance exactly 0)
    lc = np.empty(n)
    if do_d:
        mean = 0.0
        for i in range(n):
            lc[i] = np.log(lib[i])
            mean += lc[i]
        mean /= n
        for i in range(n):
            lc[i] -= mean
    ta = np.empty(n)
    tb = np.empty(n)
    qa = np.empty(n)
    qb = np.empty(n)
    if do_l:
        for i in range(n):
            ta[i] = ra[i] / lib_raw[i]
            tb[i] = rb[i] / lib_raw[i]
            qa[i] = ta[i] / lib_raw[i]
            qb[i] = tb[i] / lib_raw[i]
    for k in range(n_groups + 1):
        g = k - 1                                       # k = 0: the full sample (no cell has group -1)
        m = n if g < 0 else n - group_size[g]
        if m < 2:
            continue
        kept_a = _centred_midranks(size_a, count_a, g, m, mid_a)
        kept_b = _centred_midranks(size_b, count_b, g, m, mid_b)
        if kept_a > 1 and kept_b > 1:                   # both genes vary in this sample
            saa = 0.0
            sbb = 0.0
            sab = 0.0
            sal = 0.0
            sbl = 0.0
            sl = 0.0
            sll = 0.0
            for i in range(n):
                if groups[i] == g:
                    continue
                da = mid_a[run_a[i]]
                db = mid_b[run_b[i]]
                saa += da * da
                sbb += db * db
                sab += da * db
                if do_d:
                    li = lc[i]
                    sal += da * li
                    sbl += db * li
                    sl += li
                    sll += li * li
            r[0, k] = sab / np.sqrt(saa * sbb)
            if do_d:
                sll -= sl * sl / m                      # sum of squares of log lib about its mean in the sample
                ea = saa
                eb = sbb
                eab = sab
                if sll > 0.0:                           # residual sums of squares and products of the two fits
                    ea -= sal * sal / sll
                    eb -= sbl * sbl / sll
                    eab -= sal * sbl / sll
                if ea > RESID_TOL * saa and eb > RESID_TOL * sbb:
                    r[1, k] = eab / np.sqrt(ea * eb)
        if do_l:
            s1a = 0.0
            s1b = 0.0
            s2a = 0.0
            s2b = 0.0
            sab = 0.0
            sqa = 0.0
            sqb = 0.0
            for i in range(n):
                if groups[i] == g:
                    continue
                s1a += ta[i]
                s1b += tb[i]
                s2a += ta[i] * ta[i]
                s2b += tb[i] * tb[i]
                sab += ta[i] * tb[i]
                sqa += qa[i]
                sqb += qb[i]
            var_a = (s2a - s1a * s1a / m) / (m - 1)
            var_b = (s2b - s1b * s1b / m) / (m - 1)
            v_a = var_a - sqa / m
            v_b = var_b - sqb / m
            if k == 0:
                if var_a > 0.0:
                    r_hat[0] = v_a / var_a
                if var_b > 0.0:
                    r_hat[1] = v_b / var_b
            if v_a > V_HAT_TOL * var_a and v_b > V_HAT_TOL * var_b:
                r[2, k] = (sab - s1a * s1b / m) / (m - 1) / np.sqrt(v_a * v_b)
    return r, r_hat


def _f8(x) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float64)


def pair_r_deleted(ya, yb, lib, groups, n_groups: int, raw_a=None, raw_b=None, lib_raw=None,
                   do_d: bool = True, do_l: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """One pair on O, D and L: the statistic on the full sample and on every sample without one group of cells.

    ``ya``, ``yb``: decontX counts of the two genes over the block's cells; ``lib``: lib_decontx_nondom; ``groups``:
    the group 0..n_groups-1 of every cell; ``raw_a``, ``raw_b``, ``lib_raw``: raw counts and lib_raw_nondom (None:
    equal to the decontX ones).  Returns ``(r, r_hat)``: ``r`` (3, n_groups + 1) with rows O, D, L, column 0 the
    full sample and column g + 1 the sample without group g, NaN where the statistic cannot be computed (a gene
    without variance; V-hat <= 0 on L) or was not asked for (``do_d``, ``do_l``); ``r_hat`` (2,) the R-hat of the
    two genes in the full sample (NaN without ``do_l``).  The rule R-hat >= 0.1 is not applied to ``r``: the caller
    applies it where it holds.  Equal to :func:`block_r_scales` with ``cells`` and ``rhat_rule=False`` (a test
    compares the two to 1e-10).
    """
    ya, yb, lib = _f8(ya), _f8(yb), _f8(lib)
    groups = np.ascontiguousarray(groups, dtype=np.int64)
    if not (ya.shape == yb.shape == lib.shape == groups.shape) or ya.ndim != 1 or ya.size < 2:
        raise ValueError("ya, yb, lib and groups must be 1-D arrays of one length, at least 2 cells")
    ra = ya if raw_a is None else _f8(raw_a)
    rb = yb if raw_b is None else _f8(raw_b)
    lr = lib if lib_raw is None else _f8(lib_raw)
    if not (ra.shape == rb.shape == lr.shape == ya.shape):
        raise ValueError("raw counts and lib_raw must have the length of the decontX arrays")
    return _pair_deleted_kernel(ya, yb, lib, ra, rb, lr, groups, n_groups, do_d, do_l)
