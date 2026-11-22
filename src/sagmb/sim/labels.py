"""Names of design cells and of random-number streams (``sim.streams``).

Every simulated dataset and every random draw of a simulation comes from ``common.rng(label)``.  ``sim.streams``
fixes the grammar of the labels; the component stream clauses (``sim.cond_generator``, ``sim.leadlag_streams``,
``sim.motifs_streams`` and the stream clause of ``sim.assoc_grid``) name their labels in it, and
``shared.streams`` builds the application labels from the same pieces.  This module writes the names and reads
them back, so that the simulation stages, the tables and the rules that read them write identical strings.

* :func:`value_token`: a factor value as its design key types it: an integer as an integer (0, not 0.0), a float
  in shortest round-trip decimal as ``repr`` writes it (1.0, 0.1 for the level 0.10, 0.05), a name as it stands.
  The type passed decides, never the value: ``0`` gives ``'0'`` and ``0.0`` gives ``'0.0'``.
* :func:`cell_id`: ``'<factor>=<value>'`` in the factor order of the design key, joined by ``','``.
* :func:`cell_label`: ``'sim.<component>.<scenario>.<cell id>'``, the dataset label without ``'.rep<r>'``; the
  scenario is omitted where the cell id begins with the arm (``'arm=...'``), and the cell where the design has
  a single cell.  :func:`dataset_label` appends ``'.rep<r>'`` with r zero-padded to the width that the
  component stream clause fixes (:func:`rep_width`), and :func:`timing_label` ``'.timing<r>'`` (not padded).
* :func:`sub`: a draw within a replicate or a design-level draw, ``'<label>.<purpose>'``; :func:`indexed` writes
  an index zero-padded to its width (``h007``, ``r07``, ``b012``).  :func:`mcboot_label` and
  :func:`switch_label` are the two resampling families of ``sim.streams``.
* :func:`parse`: a cell, dataset, timing or resampling label back into its parts (:class:`Label`), with the
  typed factor values; ``parse(label).label == label`` for every label of the grammar.

Standard library only.  Seeds come from ``sagmb.common.seed_for(label)`` and ``sagmb.common.rng(label)``.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral

COMPONENTS = ("cond", "leadlag", "motifs", "assoc")
REP_WIDTH_MIN = 3                                  # 'at least 3 digits' (sim.streams)

_PIECE = r"[A-Za-z0-9_+\-:]+"
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")                              # a factor name
_WORD = re.compile(rf"{_PIECE}(?:(?<=[0-9])\.(?=[0-9]){_PIECE})*")         # a name value; '.' only between digits
_SCENARIO = re.compile(rf"{_PIECE}(?:\.{_PIECE})*")                        # a scenario token (plasmode.B_plasma)
_TOKEN = re.compile(r"[A-Za-z0-9_+\-:=,]+(?:\.[A-Za-z0-9_+\-:=,]+)*")      # a token of sub(); may be a cell id
_INT = re.compile(r"-?(?:0|[1-9][0-9]*)")
_NUMBER = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_MARK = re.compile(r"\.(?:rep([0-9]{3,})|timing(0|[1-9][0-9]*)|(mcboot))(?=\.|$)")


# ----------------------------------------------------------------------------
# Tokens and cell ids
# ----------------------------------------------------------------------------


def value_token(v) -> str:
    """The token of a factor value: ``str`` of an integer, ``repr`` of a float, a name as it stands.

    Numpy integers and ``numpy.float64`` give the token of the Python number.  Refused: booleans; floats that
    are not 64-bit (``numpy.float32(0.1)`` is not 0.1) and other number types; non-finite floats; a string that
    reads as a number (pass the number, so that its type decides the token); a string with a character
    outside letters, digits and ``_ + - :``, except a ``'.'`` between two digits (``'0.05_0.5'``).
    """
    if isinstance(v, bool):
        raise TypeError("a boolean is not a factor value")
    if isinstance(v, str):
        if not _WORD.fullmatch(v):
            raise ValueError(f"not a value token: {v!r}")
        if _NUMBER.fullmatch(v):
            raise ValueError(f"pass the number, not its string: {v!r}")
        return v
    if isinstance(v, Integral):
        return str(int(v))
    if isinstance(v, float):
        f = float(v)
        if not math.isfinite(f):
            raise ValueError(f"not a finite value: {f!r}")
        return repr(f)
    raise TypeError(f"a factor value is an integer, a 64-bit float or a name, not {type(v).__name__}")


def cell_id(factors) -> str:
    """``'<factor>=<value>,...'`` of ordered ``(name, value)`` pairs (or a mapping, in its order)."""
    pairs = list(factors.items()) if isinstance(factors, Mapping) else [tuple(p) for p in factors]
    if not pairs:
        raise ValueError("a cell id needs at least one factor")
    seen: set[str] = set()
    out = []
    for name, value in pairs:
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError(f"not a factor name: {name!r}")
        if name in seen:
            raise ValueError(f"factor {name!r} is given twice")
        seen.add(name)
        out.append(f"{name}={value_token(value)}")
    return ",".join(out)


def _typed(token: str):
    if _INT.fullmatch(token):
        return int(token)
    if _NUMBER.fullmatch(token):
        return float(token)
    return token


def parse_cell_id(cell: str) -> tuple[tuple[str, object], ...]:
    """The typed ``(name, value)`` pairs of a cell id; ``cell_id(parse_cell_id(c)) == c``.

    A value that reads as a number must be written as :func:`value_token` writes it (``'tau=0.10'``,
    ``'J=08'`` and ``'rho=-0'`` are refused).
    """
    pairs = []
    for part in cell.split(","):
        name, eq, token = part.partition("=")
        if not eq or not token:
            raise ValueError(f"not a cell id: {cell!r}")
        pairs.append((name, _typed(token)))
    if cell_id(pairs) != cell:
        raise ValueError(f"cell id {cell!r} is not written as its values are typed ({cell_id(pairs)!r})")
    return tuple(pairs)


def _cell(cell) -> str:
    """A cell given as its id, as its name, as factor pairs or as None (a design with a single cell)."""
    if cell is None or cell == "":
        return ""
    if isinstance(cell, str):
        if "=" in cell:
            parse_cell_id(cell)
        elif not re.fullmatch(_PIECE, cell):
            raise ValueError(f"not a cell name: {cell!r}")
        return cell
    return cell_id(cell)


def _index(i, width) -> str:
    if isinstance(i, bool) or not isinstance(i, Integral) or i < 0:
        raise ValueError(f"an index is a non-negative integer, not {i!r}")
    if isinstance(width, bool) or not isinstance(width, Integral) or width < 1:
        raise ValueError(f"a width is a positive integer, not {width!r}")
    s = f"{int(i):0{int(width)}d}"
    if len(s) > width:
        raise ValueError(f"index {i} does not fit the width {width}")
    return s


def indexed(prefix: str, i: int, width: int) -> str:
    """``prefix`` followed by ``i`` zero-padded to ``width`` (``indexed('h', 7, 3) == 'h007'``)."""
    if not isinstance(prefix, str) or (prefix and not re.fullmatch(r"[A-Za-z_]+", prefix)):
        raise ValueError(f"not an index prefix: {prefix!r}")
    return prefix + _index(i, width)


# ----------------------------------------------------------------------------
# Labels
# ----------------------------------------------------------------------------


def rep_width(component: str, scenario: str | None = None) -> int:
    """The width of the replicate index that the component stream clause fixes: 4 digits in the cell-state
    component (largest R - 1 = 2,999) and in the association component, 3 in the lead-lag and motif components,
    and 4 in the lead-lag global test (design ``m10``, R = 1,085)."""
    if component not in COMPONENTS:
        raise ValueError(f"not a component: {component!r}")
    if component == "leadlag":
        return 4 if scenario == "m10" else 3
    return {"cond": 4, "motifs": 3, "assoc": 4}[component]


def cell_label(component: str, scenario: str | None = None, cell=None) -> str:
    """``'sim.<component>[.<scenario>][.<cell id>]'``: the dataset label of a cell without ``'.rep<r>'``.

    ``cell`` is a cell id, a cell name (``'H0_null'``, ``'k03_phi000'``), ordered factor pairs, or None for a
    design with a single cell.  The scenario is left out, with its ``'.'``, where the cell id begins with
    ``'arm='``, whether or not it is passed.  Also the label base of an analysis cell that shares the datasets
    of its design (``cell_label('leadlag', 'core', 'profile=pulse,mechanism=M_ident')``).
    """
    if component not in COMPONENTS:
        raise ValueError(f"not a component: {component!r}")
    cid = _cell(cell)
    parts = ["sim", component]
    if scenario and not cid.startswith("arm="):
        if not isinstance(scenario, str) or not _SCENARIO.fullmatch(scenario):
            raise ValueError(f"not a scenario token: {scenario!r}")
        parts.append(scenario)
    if cid:
        parts.append(cid)
    if len(parts) == 2:
        raise ValueError("a label needs a scenario or a cell")
    return ".".join(parts)


def dataset_label(component: str, scenario: str | None, cell, r: int, width: int) -> str:
    """The label of the dataset of replicate ``r`` of a cell: ``'<cell label>.rep<r>'``, r zero-padded to
    ``width`` (at least 3 digits; an r with more digits than the width is refused)."""
    if isinstance(width, bool) or not isinstance(width, Integral) or width < REP_WIDTH_MIN:
        raise ValueError(f"the replicate index has at least {REP_WIDTH_MIN} digits, not {width!r}")
    return f"{cell_label(component, scenario, cell)}.rep{_index(r, width)}"


def timing_label(label_base: str, r: int) -> str:
    """The label of timing-only dataset ``r`` of a design or cell: ``'<label>.timing<r>'``, r not padded
    (``timing0``).  Never a replicate stream."""
    if isinstance(r, bool) or not isinstance(r, Integral) or r < 0:
        raise ValueError(f"an index is a non-negative integer, not {r!r}")
    return f"{_label(label_base)}.timing{int(r)}"


def _label(label) -> str:
    if not isinstance(label, str) or not _TOKEN.fullmatch(label):
        raise ValueError(f"not a label: {label!r}")
    return label


def sub(label: str, *tokens) -> str:
    """``label`` followed by ``'.<token>'`` for each token: a draw within a replicate (``sub(d, 'jk')``,
    ``sub(d, 'half', indexed('h', 7, 3))``), a method's draws (``sub(d, 'M3')``), a design-level draw
    (``sub(cell_label('cond', 's5'), 'profiles')``) or an application label of ``shared.streams``.

    A string token is used as it stands (letters, digits and ``_ + - : = , .``; a zero-padded index such as
    ``'007'`` is a string); a number is written by :func:`value_token`.
    """
    out = [_label(label)]
    for t in tokens:
        if isinstance(t, str):
            if not _TOKEN.fullmatch(t):
                raise ValueError(f"not a label token: {t!r}")
            out.append(t)
        else:
            out.append(value_token(t))
    return ".".join(out)


def mcboot_label(label_base: str, *tokens) -> str:
    """The stream of the Monte Carlo resampling of a cell's replicates for a reported interval:
    ``'<cell label>.mcboot[.<table or quantity>]'``."""
    return sub(label_base, "mcboot", *tokens)


def switch_label(entry: str, quantity) -> str:
    """The stream of a resampling made by a switching rule: ``'switch.<entry>.<quantity>.mcboot'``
    (``switch_label('leadlag_lambda', 0.05)``, ``switch_label('cond_fdr_claim', 'T2')``)."""
    return sub("switch", entry, quantity, "mcboot")


# ----------------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Label:
    """The parts of a simulation label (:func:`parse`)."""
    component: str
    scenario: str | None                # None where the label omits it
    cell: str | None                    # cell id or cell name; None for a design with a single cell
    kind: str                           # 'rep', 'timing', 'mcboot', or '' for the label of a cell
    r: int | None                       # replicate or timing index
    width: int | None                   # digits of the replicate index as written
    suffix: tuple[str, ...]             # what follows, split at '.'

    @property
    def factors(self) -> tuple[tuple[str, object], ...]:
        """The typed factor values of the cell id; empty for a named cell or a design with a single cell."""
        return parse_cell_id(self.cell) if self.cell and "=" in self.cell else ()

    @property
    def cell_label(self) -> str:
        return cell_label(self.component, self.scenario, self.cell)

    @property
    def label(self) -> str:
        base = self.cell_label
        if self.kind == "rep":
            base = dataset_label(self.component, self.scenario, self.cell, self.r, self.width)
        elif self.kind == "timing":
            base = timing_label(base, self.r)
        elif self.kind == "mcboot":
            base += ".mcboot"
        return ".".join((base,) + self.suffix)


def parse(label: str) -> Label:
    """The parts of the label of a cell, of a replicate or timing-only dataset, of one of their sub-streams or
    of a ``.mcboot`` resampling; ``parse(label).label == label``, and a label outside the grammar is refused.

    The cell id begins at the factor name before the first ``'='``, and what precedes it is the scenario (which
    may hold a ``'.'``, as in ``plasmode.B_plasma``).  Without factors, the first token is the scenario and the
    second, if any, the cell name.  A design-level label with one purpose token (``sim.cond.s5.profiles``)
    therefore reads as a named cell; longer design-level labels and the ``switch.*`` family are not parsed.
    """
    if not isinstance(label, str):
        raise ValueError(f"not a label: {label!r}")
    m = _MARK.search(label)
    head, tail = (label[:m.start()], label[m.end():]) if m else (label, "")
    bits = head.split(".", 2)
    if len(bits) < 3 or bits[0] != "sim" or bits[1] not in COMPONENTS or not bits[2]:
        raise ValueError(f"not a simulation label: {label!r}")
    rest = bits[2]
    eq = rest.find("=")
    if eq < 0:
        scenario, _, cell = rest.partition(".")
    else:
        dot = rest.rfind(".", 0, eq)
        scenario, cell = (rest[:dot], rest[dot + 1:]) if dot >= 0 else ("", rest)
    kind, r, width = "", None, None
    if m:
        kind = "rep" if m.group(1) else "timing" if m.group(2) else "mcboot"
        digits = m.group(1) or m.group(2)
        if digits:
            r = int(digits)
            width = len(digits) if kind == "rep" else None
    out = Label(bits[1], scenario or None, cell or None, kind, r, width,
                tuple(tail[1:].split(".")) if tail else ())
    try:
        rebuilt = out.label
    except ValueError as e:
        raise ValueError(f"not in the label grammar: {label!r} ({e})") from None
    if rebuilt != label:
        raise ValueError(f"not in the label grammar: {label!r} (it would be written {rebuilt!r})")
    return out
