"""Stream labels of the application draws of C2 (``leadlag.streams``, ``shared.streams``).

Every random draw on application data comes from ``common.rng(label)``; a label names one draw family and is
never reused for another.  This module writes the labels of the lead-lag component from their parts.  The
functions are pure string functions: no generator is created here and nothing is read.

Keys followed:

* ``leadlag.streams``: the streams added for the C2 analyses.  Matching and the global test:
  :func:`controls`, :func:`decoys`, :func:`m10`, :func:`m10_boot`, :func:`m10_pool_boot`.  Null and resampling
  draws: :func:`m1`, :func:`m3`, :func:`m13` (one stream per lineage and ordering), :func:`m4`, :func:`m5z`,
  :func:`m6`, :func:`m11`, :func:`m11_pairs`, :func:`m12` (one per lineage); :func:`method` gives the same labels
  from the method name as the keys write it.  Placebos and sensitivities: :func:`placebo_expected`,
  :func:`placebo_two_group_app`, :func:`count_split`.  Timing-only draws: :func:`app_timing`.  Tier A:
  :func:`m10u`, and every function above with the file name in place of the lineage;
* ``shared.streams``, ``leadlag.gene_split``, ``leadlag.half_samples`` and ``leadlag.placebo_orderings``: the
  streams in use since the pseudotime stage, which ``leadlag.streams`` keeps unchanged: :func:`gene_split`,
  :func:`halves`, :func:`half_root`, :func:`placebo` and :func:`placebo_two_group`.  They are written here as
  ``sagmb.leadlag.pseudotime`` writes them.

Index widths (zero-padded): the half id ``h<iii>`` 3 digits; a random projection ``proj<jj>`` and a stored
two-group ordering ``<jj>`` 2 digits; a reordering of the expected two-group curves ``<kkk>`` 3 digits; a two-group
ordering of the application stage ``<jjjj>`` 4 digits (j = 0020..0999).  An index that does not fit its width is
refused.

``<analysis>`` names the pair set and the ordering, joined by a '.' (:func:`analysis`: ``e2.u``,
``e2.two_group07``, ``literature.u``, ``core_h0025.u``).  The ordering token of the primary pseudotime is ``u``
and that of stored two-group ordering j is ``two_group<jj>`` (:func:`two_group_ordering`); the key fixes no other
ordering token.  The tokens of a lag window and of a bandwidth (:func:`window_token`, :func:`bandwidth_token`:
``L005``, ``L010``, ``L020``; ``h0025``, ``h005``, ``h010``) and :func:`half_token` are shared with the labels of
the simulation (``sagmb.sim.leadlag.design``).
"""
from __future__ import annotations

import re
from numbers import Integral

COMPONENT = "leadlag"
KINDS = ("donor", "cell")                   # the two kinds of half-samples (leadlag.halves.<lineage>.<donor|cell>)
U = "u"                                     # ordering token of the primary pseudotime

HALF_WIDTH = 3                              # h<iii>
PROJECTION_WIDTH = 2                        # proj<jj>
TWO_GROUP_WIDTH = 2                         # <jj>: the stored two-group orderings
TWO_GROUP_APP_WIDTH = 4                     # <jjjj>: the two-group orderings of the application stage
EXPECTED_WIDTH = 3                          # <kkk>: reorderings of the expected two-group curves

ORDERING_METHODS = {"M1": "m1", "M3": "m3", "M13": "m13"}                     # one stream per lineage and ordering
LINEAGE_METHODS = {"M4": "m4", "M5z": "m5z", "M6": "m6", "M11": "m11", "M12": "m12"}        # one per lineage
TIMING_UNITS = ("two_group", "m1", "m3", "m13", "halves")                     # units of leadlag.app_timing

WINDOWS = (0.05, 0.10, 0.20)                # the candidate lag windows Lambda
BANDWIDTHS = (0.025, 0.05, 0.10)            # the bandwidths h of the curves

_PIECE = r"[A-Za-z0-9_+\-]+"
_TOKEN = re.compile(_PIECE)
_DOTTED = re.compile(rf"{_PIECE}(?:\.{_PIECE})*")


# ----------------------------------------------------------------------------
# Tokens
# ----------------------------------------------------------------------------


def _token(value, what: str, dotted: bool = False) -> str:
    """A label part as it stands: letters, digits and ``_ + -``; a lineage may be a file name with a '.'."""
    if not isinstance(value, str) or not (_DOTTED if dotted else _TOKEN).fullmatch(value):
        raise ValueError(f"not a {what} token: {value!r}")
    return value


def _kind(kind: str) -> str:
    if kind not in KINDS:
        raise ValueError(f"a half is of kind {KINDS[0]!r} or {KINDS[1]!r}, not {kind!r}")
    return kind


def padded(i: int, width: int) -> str:
    """The index ``i`` zero-padded to ``width`` digits; a negative index or one with more digits is refused."""
    if isinstance(i, bool) or not isinstance(i, Integral) or i < 0:
        raise ValueError(f"an index is a non-negative integer, not {i!r}")
    s = f"{int(i):0{int(width)}d}"
    if len(s) > width:
        raise ValueError(f"index {i} does not fit {width} digits")
    return s


def half_token(half: int) -> str:
    """``h<iii>``: the id of a half-sample in 3 digits (``h007``)."""
    return "h" + padded(half, HALF_WIDTH)


def _decimal_token(prefix: str, value: float, allowed: tuple[float, ...], what: str) -> str:
    for v in allowed:
        if abs(float(value) - v) < 1e-12:
            thousandths = f"{round(1000 * v):04d}"           # 0.05 -> '0050', 0.025 -> '0025', 0.1 -> '0100'
            return prefix + (thousandths[:3] if thousandths.endswith("0") else thousandths)
    raise ValueError(f"{value!r} is not a {what} of {allowed}")


def window_token(lam: float) -> str:
    """The token of a lag window: ``L005``, ``L010`` or ``L020`` for Lambda = 0.05, 0.10 or 0.20."""
    return _decimal_token("L", lam, WINDOWS, "lag window")


def bandwidth_token(h: float) -> str:
    """The token of a bandwidth: ``h0025``, ``h005`` or ``h010`` for h = 0.025, 0.05 or 0.10."""
    return _decimal_token("h", h, BANDWIDTHS, "bandwidth")


def window_of(token: str) -> float:
    """The lag window of a token of :func:`window_token`."""
    return _value_of(token, {window_token(v): v for v in WINDOWS}, "lag window")


def bandwidth_of(token: str) -> float:
    """The bandwidth of a token of :func:`bandwidth_token`."""
    return _value_of(token, {bandwidth_token(v): v for v in BANDWIDTHS}, "bandwidth")


def _value_of(token: str, table: dict[str, float], what: str) -> float:
    if token not in table:
        raise ValueError(f"not a {what} token: {token!r}")
    return table[token]


def two_group_ordering(j: int) -> str:
    """The ordering token of stored two-group placebo ordering ``j``: ``two_group<jj>`` (``two_group07``)."""
    return "two_group" + padded(j, TWO_GROUP_WIDTH)


def analysis(pair_set: str, ordering: str = U) -> str:
    """``<pair set>.<ordering>``: the name of an analysis (``e2.u``, ``e2.two_group07``, ``dorothea_ab.u``)."""
    return f"{_token(pair_set, 'pair set')}.{_token(ordering, 'ordering')}"


def _analysis(name: str) -> str:
    parts = name.split(".") if isinstance(name, str) else []
    if len(parts) != 2:
        raise ValueError(f"an analysis is named '<pair set>.<ordering>', not {name!r}")
    return analysis(*parts)


def _label(family: str, *parts: str) -> str:
    return ".".join((COMPONENT, family) + parts)


def _lineage(lineage: str) -> str:
    return _token(lineage, "lineage", dotted=True)


# ----------------------------------------------------------------------------
# Streams in use since the pseudotime stage (shared.streams; unchanged)
# ----------------------------------------------------------------------------


def gene_split(lineage: str) -> str:
    """``leadlag.gene_split.<lineage>``: the random split of the expressed genes (``leadlag.gene_split``)."""
    return _label("gene_split", _lineage(lineage))


def halves(lineage: str, kind: str) -> str:
    """``leadlag.halves.<lineage>.<donor|cell>``: the design of the donor or cell half-samples."""
    return _label("halves", _lineage(lineage), _kind(kind))


def half_root(lineage: str, kind: str, half: int) -> str:
    """``leadlag.half_root.<lineage>.<kind>.h<iii>``: the root jitter of one half (``leadlag.half_samples``)."""
    return _label("half_root", _lineage(lineage), _kind(kind), half_token(half))


def placebo(lineage: str, j: int) -> str:
    """``leadlag.placebo.<lineage>.proj<jj>``: random projection j of the placebo orderings."""
    return _label("placebo", _lineage(lineage), "proj" + padded(j, PROJECTION_WIDTH))


def placebo_two_group(lineage: str, j: int, kind: str | None = None, half: int | None = None) -> str:
    """``leadlag.placebo_two_group.<lineage>.<jj>``: stored two-group ordering j on the full data; with ``kind``
    and ``half`` the redraw of the order within each group in that half, ``... .<jj>.<kind>.h<iii>``
    (``leadlag.placebo_orderings``)."""
    label = _label("placebo_two_group", _lineage(lineage), padded(j, TWO_GROUP_WIDTH))
    if kind is None and half is None:
        return label
    if kind is None or half is None:
        raise ValueError("a half is named by its kind and its id")
    return f"{label}.{_kind(kind)}.{half_token(half)}"


# ----------------------------------------------------------------------------
# Streams added for the C2 analyses (leadlag.streams)
# ----------------------------------------------------------------------------


def controls(lineage: str, analysis_name: str) -> str:
    """``leadlag.controls.<lineage>.<analysis>``: the matched controls of the targets (``leadlag.matching``)."""
    return _label("controls", _lineage(lineage), _analysis(analysis_name))


def decoys(lineage: str, analysis_name: str) -> str:
    """``leadlag.decoys.<lineage>.<analysis>``: the decoys of the TFs (``leadlag.matching``)."""
    return _label("decoys", _lineage(lineage), _analysis(analysis_name))


def m10(lineage: str, analysis_name: str) -> str:
    """``leadlag.m10.<lineage>.<analysis>``: the gene-level permutations of M10 (``leadlag.m10``)."""
    return _label("m10", _lineage(lineage), _analysis(analysis_name))


def m10_boot(lineage: str, analysis_name: str) -> str:
    """``leadlag.m10_boot.<lineage>.<analysis>``: the pigeonhole bootstrap of M10 (``leadlag.m10``)."""
    return _label("m10_boot", _lineage(lineage), _analysis(analysis_name))


def m10_pool_boot(analysis_name: str) -> str:
    """``leadlag.m10_pool_boot.<analysis>``: the pigeonhole bootstrap of the T pooled over the two lineages."""
    return _label("m10_pool_boot", _analysis(analysis_name))


def method(name: str, lineage: str, ordering: str | None = None) -> str:
    """The stream of the null or resampling draws of a method, from its name as the keys write it.

    M1, M3 and M13 draw once per lineage and ordering (``leadlag.m3.<lineage>.<ordering>``; the ordering is
    needed); M4, M5z, M6, M11 and M12 once per lineage (``leadlag.m6.<lineage>``; no ordering).
    """
    if name in ORDERING_METHODS:
        if ordering is None:
            raise ValueError(f"{name} draws per ordering: give the ordering token")
        return _label(ORDERING_METHODS[name], _lineage(lineage), _token(ordering, "ordering"))
    if name in LINEAGE_METHODS:
        if ordering is not None:
            raise ValueError(f"{name} has one stream per lineage, without an ordering")
        return _label(LINEAGE_METHODS[name], _lineage(lineage))
    raise ValueError(f"leadlag.streams names no stream for the method {name!r}")


def m1(lineage: str, ordering: str) -> str:
    """``leadlag.m1.<lineage>.<ordering>``: the cell-level shuffles of the legacy replica."""
    return method("M1", lineage, ordering)


def m3(lineage: str, ordering: str) -> str:
    """``leadlag.m3.<lineage>.<ordering>``: the cell-level shuffles of theta_P."""
    return method("M3", lineage, ordering)


def m13(lineage: str, ordering: str) -> str:
    """``leadlag.m13.<lineage>.<ordering>``: the permutations of the LEAP-style statistic."""
    return method("M13", lineage, ordering)


def m4(lineage: str) -> str:
    """``leadlag.m4.<lineage>``: the circular shifts."""
    return method("M4", lineage)


def m5z(lineage: str) -> str:
    """``leadlag.m5z.<lineage>``: the zero-cross-phase surrogates."""
    return method("M5z", lineage)


def m6(lineage: str) -> str:
    """``leadlag.m6.<lineage>``: the Poisson(1) cell weights."""
    return method("M6", lineage)


def m11(lineage: str) -> str:
    """``leadlag.m11.<lineage>``: the common-driver surrogates (``leadlag.secondary_estimands``)."""
    return method("M11", lineage)


def m11_pairs(lineage: str) -> str:
    """``leadlag.m11_pairs.<lineage>``: the draw of the evaluable pairs that M11 analyses."""
    return _label("m11_pairs", _lineage(lineage))


def m12(lineage: str) -> str:
    """``leadlag.m12.<lineage>``: the donor-cluster bootstrap of r_res."""
    return method("M12", lineage)


def placebo_expected(lineage: str, k: int) -> str:
    """``leadlag.placebo_expected.<lineage>.<kkk>``: within-group reordering k of the expected two-group curves
    (``leadlag.placebo_details`` (iii); k = 000..099)."""
    return _label("placebo_expected", _lineage(lineage), padded(k, EXPECTED_WIDTH))


def placebo_two_group_app(lineage: str, j: int) -> str:
    """``leadlag.placebo_two_group_app.<lineage>.<jjjj>``: two-group ordering j of the application stage
    (``leadlag.placebo_details`` (iv); j = 0020..0999, full data only)."""
    return _label("placebo_two_group_app", _lineage(lineage), padded(j, TWO_GROUP_APP_WIDTH))


def count_split(lineage: str) -> str:
    """``leadlag.count_split.<lineage>``: the Poisson thinning of the count-split sensitivity."""
    return _label("count_split", _lineage(lineage))


def app_timing(lineage: str, unit: str) -> str:
    """``leadlag.app_timing.<lineage>.<unit>``: a timing-only draw; unit two_group, m1, m3, m13 or halves."""
    if unit not in TIMING_UNITS:
        raise ValueError(f"{unit!r} is not one of {TIMING_UNITS}")
    return _label("app_timing", _lineage(lineage), unit)


def m10u(file: str) -> str:
    """``leadlag.m10u.<file>``: the random-pair sets of Tier A, ``file`` the name of the legacy lineage file.
    The other Tier A draws use the functions above with the file name as the lineage."""
    return _label("m10u", _token(file, "file", dotted=True))
