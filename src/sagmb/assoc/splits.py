"""Donor-half splits of C4: the split rule, without and with donor multiplicities (``assoc.splits``).

Keys followed:

* ``assoc.splits``: donors are taken in the order of a seeded permutation; each donor goes to the half with the
  smaller resulting imbalance D = sum_k |N_k(half 1) - N_k(half 2)| / N_k over the state terms k; ties go to the
  half with fewer donors, then to half 1; a half is closed once it holds ceil(J_d / 2) donors.  In a bootstrap
  replicate the same rule runs on the distinct drawn donors, with the counts of a donor multiplied by its
  multiplicity and the closing size counted in draws; all copies of a donor go to one half.  The half weight W_h
  is the half's share of the weights (the in-cap analysis cells) of the donors, copies counted;
* ``assoc.bootstrap`` (1) and (2): the donor draw of a replicate (J_d draws with replacement, as multiplicities)
  and its two splits.

The rule, as coded (:func:`split_reference` is the definition, in exact rational arithmetic; :func:`split_batch`
is the same rule in a compiled kernel):

1. A split has ``n`` = the number of draws (the sum of the multiplicities; the number of donors without copies)
   and the closing size ``c`` = ceil(n / 2).  N_k = sum_j m_j N_jk over the drawn donors; a state term with
   N_k = 0 is left out of D.
2. The drawn donors are taken in the given order.  A half *can take* a donor of multiplicity m when its draws
   plus m do not pass c.  Without copies this is the closing rule of the key: a half with c donors takes no
   more.
3. If exactly one half can take the donor, it goes there.  Otherwise (both can, or, with copies, neither can
   without passing c) it goes to the half with the smaller resulting D; when the two D are equal, to the half
   with fewer draws; when those are equal too, to half 1.
4. A half that holds c draws or more is closed: the other half can then take every remaining donor, so that a
   half passes c only through step 3 with a donor that neither half could take.

A tie in D is exact: the two D are compared as rational numbers.  The kernel evaluates the difference in floating
point with a bound on its rounding error; a difference inside the bound that is not zero term by term is decided
by the exact function, so that the two always agree.

Conventions: donors are coded 0..D-1 in the string order of their ids; ``counts`` is the integer matrix
``(D, K)`` of the state terms (one column per analysis state and per state of each primary lineage); a split is
the vector ``half`` of shape ``(D,)`` with 1 or 2, and 0 for a donor with multiplicity 0; ``mult`` holds the
multiplicities.  An order lists the donors in the order taken; an entry below 0 is padding, and a donor with
multiplicity 0 is passed over wherever it stands.

Not here: the lineage usability of a split (it needs the cells of each half).
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from numba import njit

# Reasons of a step of :func:`split_reference` (its ``steps`` argument)
CLOSED = "closed"                   # only one half could take the donor without passing the closing size
IMBALANCE = "imbalance"             # the half with the smaller resulting imbalance
TIE_DRAWS = "tie: fewer draws"      # equal imbalance, the half with fewer draws
TIE_HALF1 = "tie: half 1"           # equal imbalance and equal draws

# The kernel takes the sign of a float difference only when it exceeds this multiple of the sum of the absolute
# terms: 15 terms carry a relative rounding error below 2e-15, so the bound is safe by a factor of several hundred.
_REL_BOUND = 1e-12
_OK, _UNCERTAIN, _INVALID = 0, 1, 2


def closing_size(n_draws: int) -> int:
    """ceil(n_draws / 2): the draws at which a half is closed (10 for the 20 analysis donors)."""
    n = int(n_draws)
    if n < 1:
        raise ValueError("a split needs at least one draw")
    return (n + 1) // 2


# ----------------------------------------------------------------------------
# The exact rule
# ----------------------------------------------------------------------------


def _inputs(order, counts, mult) -> tuple[list[int], list[list[int]], list[int]]:
    """The drawn donors in the order taken, the counts and the multiplicities as Python integers."""
    c = np.asarray(counts)
    if c.ndim != 2 or not np.issubdtype(c.dtype, np.integer) or (c < 0).any():
        raise ValueError("the state counts are a matrix (donors, state terms) of non-negative integers")
    D = c.shape[0]
    m = np.ones(D, dtype=np.int64) if mult is None else np.asarray(mult)
    if m.shape != (D,) or not np.issubdtype(m.dtype, np.integer) or (m < 0).any():
        raise ValueError("the multiplicities are non-negative integers, one per donor")
    o = np.asarray(order)
    if o.ndim != 1 or not np.issubdtype(o.dtype, np.integer) or (o >= D).any():
        raise ValueError("an order lists donor codes below the number of donors (an entry below 0 is padding)")
    taken = [int(j) for j in o if j >= 0 and m[j] > 0]
    if sorted(taken) != [int(j) for j in np.flatnonzero(m > 0)]:
        raise ValueError("an order lists every drawn donor once")
    return taken, [[int(v) for v in row] for row in c], [int(v) for v in m]


def split_reference(order, counts, mult=None, steps: list | None = None) -> np.ndarray:
    """One split by the rule of the module docstring, in exact arithmetic.

    ``order``: the donors in the order taken, int ``(n,)``.  ``counts``: int ``(D, K)``.  ``mult``: int ``(D,)``
    or None (every donor once).  Returns ``half``, int8 ``(D,)``: 1 or 2, and 0 for a donor with multiplicity 0.
    With a list ``steps``, one tuple ``(donor, half, reason)`` per donor taken is appended to it, the reason being
    :data:`CLOSED`, :data:`IMBALANCE`, :data:`TIE_DRAWS` or :data:`TIE_HALF1`.
    """
    taken, c, m = _inputs(order, counts, mult)
    D, K = len(c), len(c[0]) if c else 0
    if not taken:
        raise ValueError("a split needs at least one drawn donor")
    closing = closing_size(sum(m))
    N = [sum(m[j] * c[j][k] for j in range(D)) for k in range(K)]
    A = [0] * K                                 # N_k(half 1) - N_k(half 2), copies counted
    n = [0, 0]                                  # draws of the two halves
    half = np.zeros(D, dtype=np.int8)
    for j in taken:
        can = [n[0] + m[j] <= closing, n[1] + m[j] <= closing]
        if can[0] != can[1]:
            h, reason = (0 if can[0] else 1), CLOSED
        else:
            # D(donor to half 1) - D(donor to half 2), a rational number
            diff = sum((Fraction(abs(A[k] + m[j] * c[j][k]) - abs(A[k] - m[j] * c[j][k]), N[k])
                        for k in range(K) if N[k] > 0), Fraction(0))
            if diff != 0:
                h, reason = (0 if diff < 0 else 1), IMBALANCE
            elif n[0] != n[1]:
                h, reason = (0 if n[0] < n[1] else 1), TIE_DRAWS
            else:
                h, reason = 0, TIE_HALF1
        half[j] = h + 1
        n[h] += m[j]
        sign = 1 if h == 0 else -1
        for k in range(K):
            A[k] += sign * m[j] * c[j][k]
        if steps is not None:
            steps.append((j, h + 1, reason))
    return half


def imbalance(half, counts, mult=None) -> Fraction:
    """D = sum_k |N_k(half 1) - N_k(half 2)| / N_k of a split, exact; N_k counts the copies, and a state term
    with N_k = 0 is left out."""
    c = np.asarray(counts)
    h = np.asarray(half)
    m = np.ones(c.shape[0], dtype=np.int64) if mult is None else np.asarray(mult)
    out = Fraction(0)
    for k in range(c.shape[1]):
        n1 = sum(int(m[j]) * int(c[j, k]) for j in range(c.shape[0]) if h[j] == 1)
        n2 = sum(int(m[j]) * int(c[j, k]) for j in range(c.shape[0]) if h[j] == 2)
        if n1 + n2 > 0:
            out += Fraction(abs(n1 - n2), n1 + n2)
    return out


# ----------------------------------------------------------------------------
# The kernel
# ----------------------------------------------------------------------------


@njit(cache=True)
def _kernel(orders, mults, counts, half, flag):  # pragma: no cover - compiled
    """The rule for a batch of splits.  ``flag[b]``: 0 done; 1 a difference of the two imbalances lay inside the
    rounding bound without being zero term by term (the caller decides the split exactly); 2 the order does not
    list every drawn donor once."""
    B, P = orders.shape
    D, K = counts.shape
    N = np.empty(K, dtype=np.int64)
    inv = np.empty(K, dtype=np.float64)
    A = np.empty(K, dtype=np.int64)
    for b in range(B):
        total = 0
        drawn = 0
        for k in range(K):
            N[k] = 0
            A[k] = 0
        for j in range(D):
            half[b, j] = 0
            m = mults[b, j]
            if m > 0:
                total += m
                drawn += 1
                for k in range(K):
                    N[k] += m * counts[j, k]
        for k in range(K):
            inv[k] = 1.0 / N[k] if N[k] > 0 else 0.0
        closing = (total + 1) // 2
        n1 = 0
        n2 = 0
        placed = 0
        state = 0
        for p in range(P):
            j = orders[b, p]
            if j < 0:
                continue
            if j >= D:
                state = 2
                break
            m = mults[b, j]
            if m == 0:
                continue
            if half[b, j] != 0:
                state = 2
                break
            can1 = n1 + m <= closing
            can2 = n2 + m <= closing
            if can1 != can2:
                h = 1 if can1 else 2
            else:
                diff = 0.0
                size = 0.0
                exact_zero = True
                for k in range(K):
                    c = m * counts[j, k]
                    t = abs(A[k] + c) - abs(A[k] - c)
                    if t != 0:
                        exact_zero = False
                        x = t * inv[k]
                        diff += x
                        size += abs(x)
                if exact_zero:
                    h = 1 if n1 <= n2 else 2
                elif diff < -_REL_BOUND * size:
                    h = 1
                elif diff > _REL_BOUND * size:
                    h = 2
                else:
                    state = 1
                    break
            half[b, j] = h
            placed += 1
            if h == 1:
                n1 += m
                for k in range(K):
                    A[k] += m * counts[j, k]
            else:
                n2 += m
                for k in range(K):
                    A[k] -= m * counts[j, k]
        if state == 0 and (placed != drawn or drawn == 0):
            state = 2
        flag[b] = state


def split_batch(orders, counts, mults=None) -> np.ndarray:
    """A batch of splits by the rule of the module docstring.

    ``orders``: int ``(B, P)``, row b the donors of split b in the order taken (P = D for a permutation of the
    donors; entries below 0 are padding).  ``counts``: int ``(D, K)``, the same for every split.  ``mults``: int
    ``(B, D)`` or ``(D,)`` (the same for every split), or None (every donor once).  Returns ``half``, int8
    ``(B, D)``, equal row by row to :func:`split_reference`.
    """
    o = np.ascontiguousarray(orders, dtype=np.int64)
    c = np.ascontiguousarray(counts, dtype=np.int64)
    if o.ndim != 2 or c.ndim != 2:
        raise ValueError("orders are (splits, positions) and the state counts (donors, state terms)")
    B, D = o.shape[0], c.shape[0]
    if mults is None:
        m = np.ones((B, D), dtype=np.int64)
    else:
        m = np.ascontiguousarray(np.broadcast_to(np.asarray(mults, dtype=np.int64), (B, D)))
    if (c.size and c.min() < 0) or (m.size and m.min() < 0):
        raise ValueError("state counts and multiplicities are non-negative")
    half = np.zeros((B, D), dtype=np.int8)
    flag = np.zeros(B, dtype=np.uint8)
    _kernel(o, m, c, half, flag)
    if flag.any():
        if (flag == _INVALID).any():
            raise ValueError("an order lists every drawn donor once, by its code (an entry below 0 is padding)")
        for b in np.flatnonzero(flag == _UNCERTAIN):
            half[b] = split_reference(o[b], c, m[b])
    return half


def split(order, counts, mult=None) -> np.ndarray:
    """One split through the kernel: ``half``, int8 ``(D,)``."""
    return split_batch(np.asarray(order)[None, :], counts, None if mult is None else np.asarray(mult)[None, :])[0]


# ----------------------------------------------------------------------------
# Half weights and the weight matrix of a set of halves
# ----------------------------------------------------------------------------


def half_weights(half, w, mult=None) -> np.ndarray:
    """W_h of the two halves: the half's share of the donor weights, copies counted.

    ``half``: ``(..., D)`` with 1, 2 or 0; ``w``: ``(D,)`` non-negative donor weights (the in-cap analysis cells of
    each donor, or their shares); ``mult``: ``(..., D)`` or None.  Returns float ``(..., 2)`` with
    W_h = sum of m_j w_j over the donors of half h / sum over both halves; the two sum to 1.  Integer weights give
    the correctly rounded share.
    """
    h = np.asarray(half)
    x = np.asarray(w) if mult is None else np.asarray(mult) * np.asarray(w)
    x = np.broadcast_to(x, h.shape)
    W = np.stack([np.where(h == 1, x, 0).sum(axis=-1), np.where(h == 2, x, 0).sum(axis=-1)], axis=-1)
    total = W.sum(axis=-1, keepdims=True)
    if (total <= 0).any():
        raise ValueError("a split without weight has no half weights")
    return W / total


def halves_matrix(half, mult=None) -> np.ndarray:
    """The halves of a batch of splits as a weight matrix: int64 ``(D, 2 B)`` with column ``2 b`` the
    multiplicity of each donor in half 1 of split b and column ``2 b + 1`` that in half 2 (0 when absent).

    ``half``: ``(B, D)`` or ``(D,)``; ``mult``: the same shape, ``(D,)`` or None (every donor once).
    """
    h = np.atleast_2d(np.asarray(half))
    m = np.ones(h.shape, dtype=np.int64) if mult is None else np.broadcast_to(np.asarray(mult, dtype=np.int64),
                                                                              h.shape)
    out = np.zeros((h.shape[1], 2 * h.shape[0]), dtype=np.int64)
    out[:, 0::2] = np.where(h == 1, m, 0).T
    out[:, 1::2] = np.where(h == 2, m, 0).T
    return out


# ----------------------------------------------------------------------------
# Draws
# ----------------------------------------------------------------------------


def draw_order(rng: np.random.Generator, n_donors: int, mult=None) -> np.ndarray:
    """The donor order of a split: the donors listed in the string order of their ids (their codes, ascending)
    and permuted by ``rng.permutation``.

    Without ``mult``: a permutation of the codes 0..n_donors-1.  With the multiplicities of a bootstrap replicate:
    the permutation of the codes of the distinct drawn donors, followed by -1 up to the length ``n_donors``
    (one call of ``rng.permutation`` on those codes).  int64 ``(n_donors,)``.
    """
    if mult is None:
        return rng.permutation(int(n_donors)).astype(np.int64)
    present = np.flatnonzero(np.asarray(mult) > 0)
    if np.asarray(mult).shape != (int(n_donors),) or not len(present):
        raise ValueError("the multiplicities are one per donor, at least one of them positive")
    out = np.full(int(n_donors), -1, dtype=np.int64)
    out[:len(present)] = rng.permutation(present)
    return out


def draw_multiplicities(rng: np.random.Generator, n_donors: int) -> np.ndarray:
    """The donor draw of a bootstrap replicate (``assoc.bootstrap`` (1)): ``n_donors`` draws with replacement
    from the donors (one call ``rng.integers(0, n_donors, size=n_donors)``), returned as the multiplicity of each
    donor, int64 ``(n_donors,)`` with sum ``n_donors``."""
    n = int(n_donors)
    return np.bincount(rng.integers(0, n, size=n), minlength=n).astype(np.int64)


def draw_replicate(rng: np.random.Generator, n_donors: int) -> tuple[np.ndarray, np.ndarray]:
    """The donor part of a bootstrap replicate drawn from ONE generator, in this order: the donor draw
    (:func:`draw_multiplicities`), the donor order of split 1, the donor order of split 2 (:func:`draw_order` on
    the drawn donors).  Returns ``(mult (n_donors,), orders (2, n_donors))``.  A caller whose streams are separate
    (the application: one label per draw) calls the two functions itself."""
    mult = draw_multiplicities(rng, n_donors)
    first = draw_order(rng, n_donors, mult)
    second = draw_order(rng, n_donors, mult)
    return mult, np.stack([first, second])
