"""Harness of the committed arithmetic test (``tests/sagmb/test_sim_arithmetic.py``, marker ``arithmetic``).

The test recomputes the figures that the F1 keys state (the Clopper-Pearson cut-offs, the pass probabilities of the
13 entries of ``sim.switch_register``, the budget sums) from the numbers in the keys, and compares each with the
figure as printed.  This module holds what the entry modules share: the key source, the anchored figure table and
its registration API, the comparison rule, the flag-consistency check of ``sim.replicate_policy`` (D), the seeds,
the figures that read pinned inputs and the JSON report.  The intervals are those of ``sagmb.sim.intervals``
(``shared.mc_interval``).

Key source
----------
:func:`resolve_key_source`: ``common.PRESPECIFIED`` once the F1 sections are written (``pending_f1`` empty), and
nothing else; before that the keys PRESPECIFIED already holds together with the drafted key files of the directory
named by the environment variable ``SAGMB_ARITHMETIC_KEY_DIR`` (every ``keys_*.json`` in it, objects with a list
``keys`` of ``{key, text}``), so that the texts are those PRESPECIFIED will hold after the write; a drafted key that
PRESPECIFIED already holds is an error.  The drafted files are read only through that variable, never by default;
without it (or when it names no directory) there is no source and the test skips.  The variable set while
PRESPECIFIED holds the F1 sections is an error.  The texts are ``{'<section>.<key>': text}``; the report records the
key directory by its name only, with the SHA-256 of every key file read and the F1 hash of PRESPECIFIED.

Anchored figure table
---------------------
An entry module ``entries_<name>.py`` of this package defines ``register(reg)``, which calls
:meth:`Registry.figure` once per figure: an id (unique over all modules, no spaces, and neither ``shared`` nor
``shared.<...>``, whose seeds would be those of the shared draws, below), the key and field (:func:`entry_field` for
a register entry, None for a plain key text), an anchor (an exact substring that occurs exactly once in that text,
overlapping occurrences counted, that cuts no number at either end and reads the numbers at its ends with the signs
the text gives them; :func:`locate`), the printed value or values as printed (thousands commas, ``6.5e-5``; digits
glued to a word, as in the name ``C4`` or the ordinal ``93.5th``, are no number), the printed resolution (by
default the last printed digit), the kind and the recomputing function.  The anchor holds each printed value as a
number, with its sign, as often as the figure prints it (the copies in that order), unless the figure names the
``occurrence`` of each printed value: the 0-based index of the figure's token among the anchor's number tokens equal
to that value (the tokens :func:`printed_count` counts), an int or one per printed value.  It serves a value that
repeats inside every anchor that occurs once: in '0.025 / 0.025 / 0.025 / 0.021 at a non-coverage of 0.075 (planning
case)' each substring around the second 0.025 that holds it once occurs twice in its text, and that figure is
occurrence 1 of '0.025' in the whole phrase.  A figure of a register entry that a flag can concern also names that
``entry`` and its ``role`` (below), and a figure whose recomputation reads files through
``sagmb.data.pinning.pinned_path`` declares ``pinned_inputs=True`` (below).  Kinds:

* ``exact``: deterministic arithmetic, returned as :class:`Exact` (or a bare int, Fraction, Decimal or float);
* ``monte_carlo``: model draws, returned as :class:`MonteCarlo` (:func:`mc_rate`, :func:`mc_mean`,
  :func:`mc_normal`) with at least ``min_draws`` draws (300,000 by default, the comparison rule's minimum);
* ``bound``: a value that the text states as a limit ('is at most 0.796', 'P(B_0 <= B) <= 0.032', 'at least
  0.593'), with ``op`` one of ``>=``, ``>``, ``<=``, ``<``, from either kind of result, at its printed resolution
  (below);
* ``range``: two printed endpoints ('0.95-0.96'), a tuple of two results, each at its own parameters;
* ``about``: one value or a range printed after 'about', with an explicit resolution.

The kind of a figure is read from the wording of its text when it is registered, before any run, and printed in the
report (``kind``, ``op``); it is never chosen by its outcome.  A value that the text states as a limit is a bound,
also when its printed number is the rounding of an exact value beyond it ('is at most 0.796' for 0.796484, which
holds at the printed resolution), and the same text's 'each statistic passes with 0.796' is an exact figure.  A
limit that the text gives as the value of an extreme ('exists only for n >= 325', the smallest such n) may in
addition be registered, under its own id, as an exact figure of that extreme.

Comparison rule (approved by the author on 2026-11-09)
------------------------------------------------------
An exact figure agrees when the recomputed value, rounded half up at the printed resolution, equals the printed
value; a Monte Carlo figure agrees when the 95% interval of its recomputation contains a value that rounds (half
up) to the printed figure; a bound holds when the whole 95% interval of a Monte Carlo result satisfies it,
unrounded, and when an exact result satisfies it, by its value or by its rounding half up at the printed resolution
(the approved rule states the bound clause with the Monte Carlo interval and gives an exact figure its resolution
clause; an exact bound that either clause accepts is not a changed figure, so for <= and >= the rounding decides,
'at least 0.69' for 0.687, and for < and > the value, 'below 0.90' for 0.8953); a range agrees when each endpoint
agrees by the rule of its result; an 'about' figure is compared like an exact or a Monte Carlo figure (by its
result) at its stated resolution.  Anything else is a changed figure.

Flag consistency (``sim.replicate_policy`` (D))
-----------------------------------------------
A figure with a ``role`` and an ``entry`` is checked against the threshold of its role (:data:`THRESHOLDS`):
``nominal`` (P(licence | nominal), low resolution below 0.90), ``one_cell`` (P(licence | the stated alternative or
1.5 x nominal in one row), low protection above 0.10), ``gain`` and ``defect`` (low resolution below 0.50).  Its
recomputed interval misses, meets or straddles the threshold (``undecided``, reported and never passed).  The
entry declares its lists once (:meth:`Registry.flags`: low-resolution and low-protection cases, each anchored in its
operating characteristic); a figure names its case (by default its id).  A figure that misses must have its case
in the entry's list for its role; a listed case must have a figure that misses; a listed case without a figure
fails.  An entry's lists and its role figures are registered by one module.  The thresholds are those that the
anchors of :data:`THRESHOLDS` find in the text of ``sim.replicate_policy``.

Seeds and draws
---------------
``ctx.rng(label=None)`` draws from ``common.rng('arithmetic.<figure id>[.<label>]')``, so the seed of a figure
derives from its id alone, and each stream of a figure needs its own label: a second call with the same label (or
none twice) would repeat the first stream, and is refused (verdict ``error``).  ``ctx.shared(label, fn)`` computes
``fn(rng)`` once per run from ``common.rng('arithmetic.shared.<label>')`` and gives the same value to every figure
that names the label; a figure id is never ``shared`` or ``shared.<...>``, so that no figure's own streams are those
of a shared label.  A label names one computation: a later use with another one (:func:`same_computation`: a
function with other code, defaults or closure contents, a partial with other arguments) is refused, so the closure
of ``fn`` holds its parameters (numbers, strings, arrays, tuples, lists, dicts, functions), never the context.  A
Monte Carlo result draws through these generators: a figure whose recomputation drew no seed gets verdict
``error``.  Each record lists every seed its figure used, a seed being listed before any draw from it, so that the
record of a recomputation that raises lists its seeds too (also when it raises inside a shared computation).

Pinned inputs
-------------
A figure whose recomputation reads files through ``sagmb.data.pinning.pinned_path`` (directly or through a module
that calls it) declares ``pinned_inputs=True``.  While ``{TABLES}/sim_design_inputs.csv`` (:func:`pinned_table`, the
table of ``sagmb.data.pinning``) does not exist, such a figure is not recomputed: its record gets verdict
``not run`` with the reason, and it fails no test (its anchor is still located, and a missing one is an ``error``).
Once the table exists it runs like any other figure, so a refusal of ``pinned_path`` (an unlisted, changed or
missing file) is an ``error``.  A figure that reads a pinned file without the declaration is an ``error`` while the
table does not exist (its message says so).

Report
------
:meth:`Run.write` writes one JSON record per figure (id, module, key, field, anchor, kind, op, printed,
resolution, occurrence (per printed value: the index of its token among the anchor's equal ones, or None), entry,
role, case, pinned_inputs, recomputed, rounded (none for a Monte Carlo bound), interval, SE, draws, method, seeds,
seconds, verdict ``agrees`` / ``changed`` / ``undecided`` / ``not run`` / ``error``, message, flag, flag_check) with
their ``counts`` per verdict, the flag problems, the rules over the modules it checked (``cross_module_problems``: an
id registered twice, an entry's lists declared twice or apart from its role figures), the entry modules of the
package (``entry_modules``) and those that failed to import or register (``load_errors``, recorded by
:meth:`Run.load`; such a module has no record), the key source (its kind, the key directory by its name, the SHA-256
of every key file read and the F1 hash of PRESPECIFIED), the pinned-input table (its SHA-256, None while it does not
exist) and the code that ran (``code``: ``common.git_state()``; ``code_files``: the SHA-256 of every file of it,
below), to the path of ``SAGMB_ARITHMETIC_REPORT`` (or the test's temporary directory).  The report records no
absolute path: a path in the text of an exception is written in its public form (:func:`public_text`).
``error`` marks a figure that could not be evaluated (missing anchor, a recomputation that raised, a result of the
wrong kind, with too few draws or drawn without the figure's seeds).  The test fails with one line per figure that
was run and does not agree (key, anchor, printed, recomputed, SE and interval, draws, seeds), per flag problem, per
broken rule over the entry modules and per module that does not load; a figure that is ``not run`` fails nothing.

``code_files`` maps each file of the code that ran, by its path relative to the repository (:func:`code_key`), to
the SHA-256 of its bytes: harness.py, the repository modules that the recomputations import (every ``*.py`` file of
src/sagmb/sim/, also one that no recomputation imports, src/sagmb/data/pinning.py and src/sagmb/common.py), and
every entry module that the run loads (:meth:`Run.load`, also one that fails to register) with the modules of this
package that it imports, directly or through another one (``entries_e12`` imports ``entries_e11``).  The digest of
``git status --porcelain`` in ``code`` sees only the status and the name of a modified or untracked file, and of an
untracked directory only its name, so it stays the same when such a file changes again or a file is added to an
untracked directory; ``code_files`` changes with any byte of these files.  Each file is hashed when the run first
reaches it: the harness and the repository modules when the :class:`Run` is created, an entry module and the modules
it imports when the run first loads it.  A load that imports a module, or a check whose recomputation imports one
inside a function, hashes its file again, so that the record holds the bytes the module runs from: a repository
module that no earlier load imported (``sagmb.data.pinning`` and ``sagmb.sim.c4_model`` are imported by the first
load of an entry module that imports them), or an entry module whose earlier import failed (a failed import keeps no
module, so that a later load, as test_entry_module after the anchors test, imports the file anew; an entry module
whose import fails again records the bytes of its last attempt, whose error ``load_errors`` holds).  A module that
has been imported is not imported again, so that an edit made while the run goes on does not change its record; a
module imported before the run (the harness and the modules it imports, at collection) is recorded as it was when
the run first reached it.  A module without a file (a test's synthetic module) adds none, a file outside the
repository (a test's) is keyed by its name, and a file that cannot be read has None.

Example entry module::

    from sim_arithmetic import harness as H
    from sagmb.sim import intervals as I

    def register(reg):
        reg.figure("mc_interval.max_pass.n1000", key="shared.mc_interval",
                   anchor="is 2, 7, 25, 58, 126 and 196", printed="58", kind="exact",
                   recompute=lambda ctx: I.max_passing_count(1000, 0.075))
        # the J* = 8 figure of '0.025 / 0.025 / 0.025 / 0.021 at a non-coverage of 0.075 (planning case)'
        reg.figure("e03.ii.nc075.j8", key=H.REGISTER, field=H.entry_field(3), kind="monte_carlo",
                   anchor="0.025 / 0.025 / 0.025 / 0.021 at a non-coverage of 0.075 (planning case)",
                   printed="0.025", occurrence=1, recompute=rule_ii_at_0075_j8)
"""
from __future__ import annotations

import ast
import functools
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
import pkgutil
import re
import sys
import time
import traceback
import types
from dataclasses import dataclass, field as dc_field
from decimal import Decimal
from fractions import Fraction
from numbers import Real
from pathlib import Path
from typing import Callable, Iterable, Mapping

import numpy as np

from sagmb import common
from sagmb.sim import intervals as I

KEY_DIR_ENV = "SAGMB_ARITHMETIC_KEY_DIR"
REPORT_ENV = "SAGMB_ARITHMETIC_REPORT"
REPORT_NAME = "arithmetic_report.json"
REPORT_FORMAT = 2
REGISTER = "sim.switch_register"
POLICY = "sim.replicate_policy"
SHARED = "shared"                       # the first id component of the shared draws' seed labels
MIN_DRAWS = 300_000
KINDS = ("exact", "monte_carlo", "bound", "range", "about")
OPS = (">=", ">", "<=", "<")
NOT_RUN = "not run"
VERDICTS = ("agrees", "changed", "undecided", NOT_RUN, "error")
PASSING = ("agrees", NOT_RUN)           # the verdicts that fail no test
FLAG_LISTS = ("low_resolution", "low_protection")
ENTRY_PREFIX = "entries_"
PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[2]      # the repository that holds this package (tests/sagmb/sim_arithmetic)
# the repository modules that the recomputations import, under the sagmb package that the run imports: every *.py
# file of sim/ and two modules
REPOSITORY_CODE = ("sim", "data/pinning.py", "common.py")
PINNED_TABLE = "sim_design_inputs.csv"  # sagmb.data.pinning.TABLE_NAME, under common.TABLES
COMPARISON_RULE = ("an exact figure equals the printed value at its printed resolution, rounded half up; a Monte "
                   "Carlo figure agrees when the 95% interval of its recomputation (at least 300,000 draws, fixed "
                   "seeds) contains a value that rounds to the printed figure; a bound holds when the whole 95% "
                   "interval of a Monte Carlo result satisfies it, unrounded, and when an exact result satisfies it, "
                   "by its value or rounded half up at the printed resolution; a range is compared endpoint by "
                   "endpoint at its own parameters; anything else is a changed figure")

# a printed number: digits with thousands commas or plain, decimals, an exponent; not part of a name (C4, z_0.975,
# 0.05_0.5) or of an ordinal (90th, 93.5th), and never its integer part alone (no token ends before '.<digit>')
NUMBER = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?(?!\w|\.\d)")
PRINTED = re.compile(r"[-\u2212]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?")
FIELD_PART = re.compile(r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?:\[(?P<entry>\d+)\])?")
KEY_NAME = re.compile(r"[a-z_][a-z0-9_]*\.[A-Za-z0-9_]+")


class HarnessError(RuntimeError):
    """A key source or a run that the harness cannot use."""


class RegistrationError(ValueError):
    """An entry module registered a figure or a flag list outside the format of the table."""


class AnchorError(LookupError):
    """A key, field or anchor that does not resolve to exactly one place in the key texts."""


# ----------------------------------------------------------------------------
# Thresholds of sim.replicate_policy (D)
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Threshold:
    flag_list: str          # the entry list that names the cases that miss it
    misses_when: str        # 'below' or 'above'
    value: Decimal
    anchor: str             # the clause of sim.replicate_policy that states it


_GAIN_CLAUSE = ("are reported as low-resolution in their switching direction when P(the rule switches | the gain its "
                "register entry states, or, for the defect test, twice the nominal rate) is below 0.50")
THRESHOLDS = {
    "nominal": Threshold("low_resolution", "below", Decimal("0.90"),
                         "a rule whose first probability is below 0.90 is reported as low-resolution"),
    "one_cell": Threshold("low_protection", "above", Decimal("0.10"),
                          "a rule whose second probability exceeds 0.10 as low-protection"),
    "gain": Threshold("low_resolution", "below", Decimal("0.50"), _GAIN_CLAUSE),
    "defect": Threshold("low_resolution", "below", Decimal("0.50"), _GAIN_CLAUSE),
}


# ----------------------------------------------------------------------------
# Printed numbers, fields and anchors
# ----------------------------------------------------------------------------


def printed_value(s: str) -> Decimal:
    """The exact decimal of a printed figure ('1,300', '0.50', '6.5e-5', '-0.05')."""
    if not isinstance(s, str) or not PRINTED.fullmatch(s.strip()):
        raise ValueError(f"not a printed number: {s!r}")
    return Decimal(s.strip().replace(",", "").replace("\u2212", "-"))


def printed_resolution(s: str) -> Decimal:
    """The resolution of a printed figure: its last printed digit ('0.50' -> 0.01, '1,300' -> 1, '6.5e-5' -> 1e-6)."""
    return Decimal(1).scaleb(printed_value(s).as_tuple().exponent)


def numbers_in(text: str) -> list[str]:
    """The unsigned number tokens of a text, as printed."""
    return [m.group(0) for m in NUMBER.finditer(text)]


def _signed(text: str, start: int) -> bool:
    """Whether the number at ``start`` carries a minus sign: a '-' or U+2212 right before it that follows no word
    character (the dash of a range '0.95-0.96' and the hyphen of 'level-0.10' are no signs) and no '+' ('+-0.05'
    is plus or minus 0.05)."""
    if start < 1 or text[start - 1] not in "-\u2212":
        return False
    return start < 2 or not (text[start - 2].isalnum() or text[start - 2] in "_+")


def _number_spans(s: str) -> list[tuple[int, int, bool]]:
    """``(start, end, signed)`` of every number token of ``s``."""
    return [(m.start(), m.end(), _signed(s, m.start())) for m in NUMBER.finditer(s)]


def printed_count(anchor: str, printed: str) -> int:
    """How often ``printed`` occurs in ``anchor`` as a whole number token (with its sign, if any)."""
    sign = printed[:1] in ("-", "\u2212")
    body = printed[1:] if sign else printed
    return sum(1 for m in NUMBER.finditer(anchor) if m.group(0) == body and _signed(anchor, m.start()) == sign)


def entry_field(entry: int, member: str = "operating_characteristic") -> str:
    """The field of a member of register entry ``entry`` (selected by its entry number, not its list position)."""
    return f"entries[{int(entry)}].{member}"


def field_text(texts: Mapping, key: str, field: str | None = None) -> str:
    """The text of ``key`` (field None) or of a field of a structured key text.

    A field is a '.'-separated path of members; ``name[n]`` selects from the list ``name`` the item whose member
    ``entry`` equals n (``entries[10].operating_characteristic`` of ``sim.switch_register``).
    """
    if key not in texts:
        raise AnchorError(f"key {key} is not in the key source")
    v = texts[key]
    where = key
    for part in (field.split(".") if field else ()):
        m = FIELD_PART.fullmatch(part)
        if not m:
            raise AnchorError(f"{key}: malformed field {field!r}")
        if not isinstance(v, Mapping) or m["name"] not in v:
            raise AnchorError(f"{where} has no member {m['name']!r}")
        v, where = v[m["name"]], f"{where}.{m['name']}"
        if m["entry"] is not None:
            n = int(m["entry"])
            items = [it for it in v if isinstance(it, Mapping) and it.get("entry") == n] if isinstance(v, list) else []
            if len(items) != 1:
                raise AnchorError(f"{where} has {len(items)} items with entry {n}")
            v, where = items[0], f"{where}[{n}]"
    if not isinstance(v, str):
        raise AnchorError(f"{where} is not a text")
    return v


def _continues(text: str, i: int) -> bool:
    """Whether a number goes on at ``text[i]`` (a digit, or '.', ',' or an exponent followed by a digit)."""
    if i >= len(text):
        return False
    if text[i].isdigit():
        return True
    if text[i] in ".," and i + 1 < len(text) and text[i + 1].isdigit():
        return True
    return text[i] in "eE" and re.match(r"[-+]?\d", text[i + 1:i + 3]) is not None


def _occurrences(text: str, anchor: str) -> list[int]:
    """Every position of ``anchor`` in ``text``, overlapping occurrences included (``str.count`` finds one
    '0.50 / 0.50' in '0.50 / 0.50 / 0.50', which holds two)."""
    out: list[int] = []
    i = text.find(anchor)
    while i >= 0:
        out.append(i)
        i = text.find(anchor, i + 1)
    return out


def locate(texts: Mapping, key: str, field: str | None, anchor: str) -> int:
    """The position of ``anchor`` in the field text; AnchorError unless it occurs exactly once, overlapping
    occurrences counted, and cuts no number: the numbers the anchor reads are those the text reads at the same
    places, with the same signs, and it neither starts nor ends inside a number or a name with digits ('8, 126'
    inside '58, 126', '0.87' inside '0.875', ',300' inside '1,300', '1 40.73' of 'C1 40.73', '0.3' of '-0.3' and
    '-0.96' of the range '0.95-0.96' are refused)."""
    if not anchor:
        raise AnchorError("an anchor is a non-empty string")
    text = field_text(texts, key, field)
    where = f"{key}" + (f" {field}" if field else "")
    hits = _occurrences(text, anchor)
    if len(hits) != 1:
        raise AnchorError(f"anchor {anchor!r} occurs {len(hits)} times in {where}")
    pos = hits[0]
    end = pos + len(anchor)
    read = [(a - pos, b - pos, sign) for a, b, sign in _number_spans(text) if a < end and b > pos]
    if read != _number_spans(anchor) or \
            (anchor[0].isdigit() and pos > 0 and (text[pos - 1].isdigit() or (
                text[pos - 1] in ".," and pos > 1 and text[pos - 2].isdigit()))) or \
            (anchor[-1].isdigit() and _continues(text, end)):
        raise AnchorError(f"anchor {anchor!r} cuts a number of {where}")
    return pos


# ----------------------------------------------------------------------------
# Public text and pinned inputs
# ----------------------------------------------------------------------------

# an absolute path in the text of an exception: a '/' at the start, after a space, a quote, a bracket, '=', ':' or ','
# (never inside a word, a number, a ratio 'a/b' or a placeholder path '{OUT}/...'), with at least two components, up
# to a space, a quote, a bracket or one of ',;:'
_ABS_PATH = re.compile(r"(?<![^\s'\"(\[=:,])/(?:[^\s'\"()\[\],;:/]+/)+[^\s'\"()\[\],;:/]*")
# the same path in quotes (an OSError quotes its file name), up to the closing quote: its components are those of an
# unquoted path, but may also hold a space between two other characters ('/ 0.025 / 0.021' is no path)
_PART = r"[^\s'\"()\[\],;:/](?:[^\n'\"()\[\],;:/]*[^\s'\"()\[\],;:/])?"
_QUOTED_PATH = re.compile(rf"(?<![^\s(\[=:,])(['\"])(/(?:{_PART}/)+(?:{_PART})?)\1")
# a root stands where an absolute path starts, and ends where one of its components ends or at a full stop that ends
# the text or a sentence ('<root>.git' is another path)
_ROOT_START, _ROOT_END = r"(?<![^\s'\"(\[=:,])", r"(?=/|$|[\s'\"()\[\],;:]|\.(?:\s|$))"


def _last_component(path: str) -> str:
    return path.rstrip("/").rsplit("/", 1)[-1]


def public_text(text: str) -> str:
    """``text`` (the message of an exception) without an absolute path: a path under ``common.TABLES``,
    ``common.INPUTS``, ``common.OUT`` or the repository in its public form (``{TABLES}/...``, ``{INPUTS}/...``,
    ``{OUT}/...``, ``{REPO}/...``), one on the external drive (``common.OUT_EXT``, ``common.EXT``) as ``OUT_EXT/...``
    or ``EXT/...``, any other by its last component, so that the report records no machine path.

    The roots are replaced first, the longest first, each as a whole string, so that a root may hold a space (a
    checkout under 'My Projects', ``SAGMB_OUT`` on a drive whose name has one): the repository, ``TABLES``,
    ``INPUTS`` and ``OUT`` in their absolute and their resolved forms, the external drive (its default path holds a
    space, and the refusal of ``sagmb.data.pinning.input_key`` prints the path it is given unquoted) as written only.
    A path outside them ends at a space, a quote, a bracket or one of ',;:', as nothing else marks its end, except in
    quotes (an OSError quotes its file name), where its components may hold a space; so an unquoted one that holds a
    space keeps the words after it."""
    # the external drive (its default path holds a space) as written only, so that no call touches it, and first, so
    # that a form it shares with a root keeps the root's label; its labels are those of sagmb.data.pinning
    forms = [(label, os.path.abspath(root)) for label, root in (("EXT", common.EXT), ("OUT_EXT", common.OUT_EXT))]
    forms += [(label, form) for label, root in (("{REPO}", common.REPO), ("{OUT}", common.OUT),
                                                ("{INPUTS}", common.INPUTS), ("{TABLES}", common.TABLES))
              for form in (os.path.abspath(root), os.path.realpath(root))]
    roots = sorted({form.rstrip("/"): label for label, form in forms}.items(), key=lambda r: -len(r[0]))
    s = str(text)
    for form, label in roots:
        if form:
            s = re.sub(_ROOT_START + re.escape(form) + _ROOT_END, lambda m, label=label: label, s)
    s = _QUOTED_PATH.sub(lambda m: m[1] + _last_component(m[2]) + m[1], s)
    return _ABS_PATH.sub(lambda m: _last_component(m.group(0)), s)


def pinned_table() -> Path:
    """The table of the pinned inputs, ``{TABLES}/sim_design_inputs.csv`` (``sagmb.data.pinning.table_path()``), at
    call time."""
    return common.TABLES / PINNED_TABLE


def pinned_table_state() -> dict:
    """The pinned-input table as the report records it: its public path and the SHA-256 of its bytes (None while it
    does not exist)."""
    p = pinned_table()
    return {"path": f"{{TABLES}}/{PINNED_TABLE}", "sha256": common.sha256_file(p) if p.is_file() else None}


NOT_RUN_REASON = (f"the figure reads pinned inputs (sagmb.data.pinning.pinned_path) and {{TABLES}}/{PINNED_TABLE} "
                  "does not exist yet (python -m sagmb.data.pinning write); it runs once the table exists")
UNDECLARED_PINNED = ("; a figure whose recomputation reads pinned inputs declares pinned_inputs=True, and is "
                     f"'{NOT_RUN}' while {{TABLES}}/{PINNED_TABLE} does not exist")


# ----------------------------------------------------------------------------
# Recomputed results
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Exact:
    """A deterministic recomputation (int, Fraction, Decimal or float), compared by its rounding."""
    value: object


@dataclass(frozen=True)
class MonteCarlo:
    """A recomputation from model draws, with its 95% interval."""
    estimate: float
    lower: float
    upper: float
    draws: int
    se: float | None = None
    method: str = ""


def mc_rate(events: int, draws: int) -> MonteCarlo:
    """``events`` of ``draws`` model draws: the rate with its Clopper-Pearson 95% interval (shared.mc_interval)."""
    events, draws = int(events), int(draws)
    lo, up = I.clopper_pearson(events, draws)
    p = events / draws
    return MonteCarlo(p, lo, up, draws, math.sqrt(p * (1.0 - p) / draws), "clopper-pearson")


def mc_mean(values) -> MonteCarlo:
    """The mean of per-draw values: mean +- 1.96 SD / sqrt(n) (shared.mc_interval's interval of a mean)."""
    v = np.asarray(values, dtype=float).ravel()
    mu, lo, up = I.mean_interval(v)
    return MonteCarlo(mu, lo, up, int(v.size), float(v.std(ddof=1)) / math.sqrt(v.size), "mean +- 1.96 SD/sqrt(n)")


def mc_normal(estimate: float, se: float, draws: int) -> MonteCarlo:
    """An estimate from ``draws`` model draws with a known standard error: estimate +- 1.96 SE."""
    h = I.Z_MEAN * float(se)
    return MonteCarlo(float(estimate), float(estimate) - h, float(estimate) + h, int(draws), float(se),
                      "estimate +- 1.96 SE")


def _is_number(v) -> bool:
    return isinstance(v, (Real, Decimal, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))


def _bounds(r) -> tuple[Fraction, Fraction]:
    if isinstance(r, Exact):
        v = I.as_fraction(r.value)
        return v, v
    return I.as_fraction(r.lower), I.as_fraction(r.upper)


def _satisfies(op: str, lo: Fraction, hi: Fraction, b: Fraction) -> bool:
    """Whether every value of [lo, hi] satisfies ``op b``."""
    return {">=": lo >= b, ">": lo > b, "<=": hi <= b, "<": hi < b}[op]


# ----------------------------------------------------------------------------
# Registration
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Figure:
    """One row of the anchored figure table."""
    id: str
    key: str
    field: str | None
    anchor: str
    printed: tuple[str, ...]
    resolution: tuple[Decimal, ...]          # per printed value (a bound's is its printed resolution)
    kind: str
    recompute: Callable
    op: str | None = None
    entry: int | None = None
    role: str | None = None
    case: str | None = None
    min_draws: int = MIN_DRAWS
    module: str = ""
    note: str = ""
    occurrence: tuple[int | None, ...] = ()  # per printed value: its index among the anchor's equal tokens, or None
    pinned_inputs: bool = False              # the recomputation reads files through pinning.pinned_path


@dataclass(frozen=True)
class FlagLists:
    """The low-resolution and low-protection cases of one register entry, each with its anchor."""
    entry: int
    key: str
    field: str | None
    low_resolution: Mapping[str, str]
    low_protection: Mapping[str, str]
    module: str = ""

    def list_of(self, case: str) -> list[str]:
        return [n for n in FLAG_LISTS if case in getattr(self, n)]


def _positive_int(v) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool) and v >= 1


def _cases(cases, what: str, probs: list[str]) -> dict[str, str]:
    items = cases.items() if isinstance(cases, Mapping) else cases
    out: dict[str, str] = {}
    for item in items:
        if not (isinstance(item, (tuple, list)) and len(item) == 2):
            probs.append(f"{what}: a case is a (name, anchor) pair")
            continue
        case, anchor = item
        if not isinstance(case, str) or not case:
            probs.append(f"{what}: a case name is a non-empty string")
        elif not isinstance(anchor, str) or not anchor:
            probs.append(f"{what}: case {case!r} needs a non-empty anchor")
        elif case in out:
            probs.append(f"{what}: case {case!r} listed twice")
        else:
            out[case] = anchor
    return out


class Registry:
    """The figures and flag lists that one entry module registers (``register(reg)``)."""

    def __init__(self, module: str = ""):
        self.module = module
        self.figures: dict[str, Figure] = {}
        self.flag_lists: dict[int, FlagLists] = {}

    def figure(self, id: str, *, key: str, anchor: str, printed, kind: str, recompute: Callable,
               field: str | None = None, resolution=None, op: str | None = None, entry: int | None = None,
               role: str | None = None, case: str | None = None, min_draws: int = MIN_DRAWS, occurrence=None,
               pinned_inputs: bool = False, note: str = "") -> Figure:
        """Register one figure (see the module docstring); raises RegistrationError listing every problem.

        ``occurrence``: None, or for a printed value that the anchor holds more than once the 0-based index of the
        figure's token among the anchor's number tokens equal to it (an int, or a tuple with one int or None per
        printed value).  ``pinned_inputs``: the recomputation reads files through ``sagmb.data.pinning.pinned_path``.
        """
        probs: list[str] = []
        if not isinstance(id, str) or not id or any(c.isspace() for c in id):
            probs.append("an id is a non-empty string without spaces")
        elif id.split(".", 1)[0] == SHARED:
            probs.append(f"an id is neither '{SHARED}' nor '{SHARED}.<...>' (ctx.shared seeds its draws from "
                         f"'arithmetic.{SHARED}.<label>', and a figure's own streams from 'arithmetic.<id>')")
        elif id in self.figures:
            probs.append("duplicate id")
        if not isinstance(key, str) or not KEY_NAME.fullmatch(key):
            probs.append(f"key {key!r} is not '<section>.<key>'")
        if field is not None and (not isinstance(field, str) or
                                  not all(FIELD_PART.fullmatch(p) for p in field.split("."))):
            probs.append(f"malformed field {field!r}")
        if kind not in KINDS:
            probs.append(f"kind {kind!r} is not one of {KINDS}")
        printed_t = tuple(printed) if isinstance(printed, (tuple, list)) else (printed,)
        expected = {"range": (2,), "about": (1, 2)}.get(kind, (1,))
        if len(printed_t) not in expected:
            probs.append(f"a {kind} figure prints {' or '.join(map(str, expected))} value(s), not {len(printed_t)}")
        bad = [p for p in printed_t if not isinstance(p, str) or not PRINTED.fullmatch(p)]
        if bad:
            probs.append(f"printed values {bad!r} are not numbers as printed")
        if (kind == "bound") != (op is not None):
            probs.append("a bound needs op, and only a bound has one")
        elif op is not None and op not in OPS:
            probs.append(f"op {op!r} is not one of {OPS}")
        res: tuple = ()
        if not bad and len(printed_t) in expected:
            res = self._resolutions(kind, printed_t, resolution, probs)
        occ: tuple = ()
        if not isinstance(anchor, str) or not anchor:
            probs.append("an anchor is a non-empty string")
        elif not bad:
            occ = self._occurrences(anchor, printed_t, occurrence, probs)
        if not isinstance(pinned_inputs, bool):
            probs.append("pinned_inputs is True or False")
        if role is not None and role not in THRESHOLDS:
            probs.append(f"role {role!r} is not one of {tuple(THRESHOLDS)}")
        if role is not None and entry is None:
            probs.append("a figure with a role names its register entry")
        if entry is not None and not _positive_int(entry):
            probs.append(f"entry {entry!r} is not a positive integer")
        if case is not None and (role is None or not isinstance(case, str) or not case):
            probs.append("a case is a non-empty string, and only a figure with a role has one")
        if not isinstance(min_draws, int) or min_draws < MIN_DRAWS:
            probs.append(f"min_draws must be an integer >= {MIN_DRAWS:,}")
        if not callable(recompute):
            probs.append("recompute is not callable")
        if probs:
            raise RegistrationError(f"{self.module or 'registry'}: figure {id!r}: " + "; ".join(probs))
        fig = Figure(id, key, field, anchor, printed_t, res, kind, recompute, op,
                     int(entry) if entry is not None else None, role,
                     (case if case is not None else id) if role is not None else None,
                     min_draws, self.module, note, tuple(None if k is None else int(k) for k in occ), pinned_inputs)
        self.figures[id] = fig
        return fig

    @staticmethod
    def _occurrences(anchor: str, printed: tuple, occurrence, probs: list[str]) -> tuple:
        """One occurrence per printed value.  None: the anchor holds the value as often as the figure prints it (the
        copies in that order); an int: the 0-based index of the figure's token among the anchor's number tokens equal
        to the value, with its sign.  The copies of one printed value name each its own token, or none does."""
        given = tuple(occurrence) if isinstance(occurrence, (tuple, list)) else (occurrence,) * len(printed)
        if len(given) != len(printed):
            probs.append("one occurrence per printed value")
            return ()
        for p in dict.fromkeys(printed):
            ks = [k for q, k in zip(printed, given) if q == p]
            n = printed_count(anchor, p)
            if all(k is None for k in ks):
                if n != len(ks):
                    probs.append(f"printed {p} occurs {n} times as a number in the anchor (needs {len(ks)}"
                                 + (", or name its occurrence)" if n > len(ks) else ")"))
            elif any(k is None for k in ks):
                probs.append(f"printed {p} is printed {len(ks)} times: name the occurrence of each copy or of none")
            else:
                out = [k for k in ks if not (isinstance(k, (int, np.integer)) and not isinstance(k, bool)
                                             and 0 <= k < n)]
                if out:
                    probs.append(f"occurrence {out[0]!r} of printed {p}: the anchor holds it {n} times")
                elif len({int(k) for k in ks}) < len(ks):
                    probs.append(f"the copies of printed {p} name one occurrence twice")
        return given

    @staticmethod
    def _resolutions(kind: str, printed: tuple, resolution, probs: list[str]) -> tuple:
        if kind == "bound":
            if resolution is not None:
                probs.append("a bound has no resolution of its own (an exact result is rounded at the printed "
                             "resolution, a Monte Carlo interval is compared unrounded)")
            return tuple(printed_resolution(p) for p in printed)
        if resolution is None:
            if kind == "about":
                probs.append("an 'about' figure states its resolution")
                return ()
            return tuple(printed_resolution(p) for p in printed)
        given = resolution if isinstance(resolution, (tuple, list)) else (resolution,) * len(printed)
        if len(given) != len(printed):
            probs.append("one resolution per printed value")
            return ()
        out = []
        for p, r in zip(printed, given):
            try:
                rd = I.as_resolution(r)
                I.half_up_interval(printed_value(p), rd)       # the printed value is a multiple of it
                out.append(rd)
            except (ValueError, ArithmeticError, TypeError) as e:
                probs.append(f"resolution {r!r} of {p}: {e}")
        return tuple(out)

    def flags(self, entry: int, *, low_resolution=(), low_protection=(), key: str = REGISTER,
              field: str | None = None) -> FlagLists:
        """Declare the low-resolution and low-protection cases of register entry ``entry`` (each a case name with
        an anchor in ``key``/``field``, by default the entry's operating characteristic); empty lists are a
        statement too.  Raises RegistrationError."""
        probs: list[str] = []
        if not _positive_int(entry):
            probs.append(f"entry {entry!r} is not a positive integer")
        elif int(entry) in self.flag_lists:
            probs.append("flag lists declared twice")
        lr = _cases(low_resolution, "low_resolution", probs)
        lp = _cases(low_protection, "low_protection", probs)
        both = sorted(set(lr) & set(lp))
        if both:
            probs.append(f"cases {both} are in both lists")
        if probs:
            raise RegistrationError(f"{self.module or 'registry'}: flags of entry {entry!r}: " + "; ".join(probs))
        fld = field if field is not None else (entry_field(entry) if key == REGISTER else None)
        fl = FlagLists(int(entry), key, fld, lr, lp, self.module)
        self.flag_lists[int(entry)] = fl
        return fl


# ----------------------------------------------------------------------------
# One computation per shared label
# ----------------------------------------------------------------------------


_EMPTY_CELL = object()
_COMPOSITE = (types.FunctionType, functools.partial, types.MethodType, tuple, list, dict)


def _cell_contents(fn: types.FunctionType) -> tuple:
    out = []
    for cell in fn.__closure__ or ():
        try:
            out.append(cell.cell_contents)
        except ValueError:                      # a cell not filled yet
            out.append(_EMPTY_CELL)
    return tuple(out)


def _same(x, y, seen: dict) -> bool:
    if x is y:
        return True
    if type(x) is not type(y):
        return False
    if isinstance(x, _COMPOSITE):
        pair = (id(x), id(y))
        if pair in seen:                        # met again inside itself (a recursive closure): the same so far
            return True
        seen[pair] = (x, y)                     # held, so that no id is reused while the comparison runs
    if isinstance(x, types.FunctionType):
        return (x.__code__ == y.__code__ and x.__globals__ is y.__globals__
                and _same(x.__defaults__, y.__defaults__, seen) and _same(x.__kwdefaults__, y.__kwdefaults__, seen)
                and _same(_cell_contents(x), _cell_contents(y), seen))
    if isinstance(x, functools.partial):
        return _same((x.func, x.args, x.keywords), (y.func, y.args, y.keywords), seen)
    if isinstance(x, types.MethodType):
        return _same(x.__func__, y.__func__, seen) and _same(x.__self__, y.__self__, seen)
    if isinstance(x, types.BuiltinFunctionType):
        return x.__name__ == y.__name__ and _same(x.__self__, y.__self__, seen)
    if isinstance(x, np.ndarray):
        try:
            return x.shape == y.shape and x.dtype == y.dtype and bool(
                np.array_equal(x, y, equal_nan=x.dtype.kind in "fc"))
        except (TypeError, ValueError):
            return False
    if isinstance(x, (tuple, list)):
        return len(x) == len(y) and all(_same(u, v, seen) for u, v in zip(x, y))
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(_same(x[k], y[k], seen) for k in x)
    if isinstance(x, (float, np.floating)) and math.isnan(x) and math.isnan(y):
        return True
    try:
        eq = x == y
    except Exception:  # noqa: BLE001 - a part that cannot be compared counts as different
        return False
    return eq is True or (isinstance(eq, np.bool_) and bool(eq))


def same_computation(a, b) -> bool:
    """Whether two callables given to :meth:`Context.shared` are one computation: the same object, functions with
    equal code (compiled from the same source line, so that a label's computation is written once), the same
    globals and the same defaults and closure contents, partials of one computation with the same arguments, or
    methods of one function bound to the same object.  Their parts compare by value and type (numbers, strings,
    arrays, tuples, lists, dicts; callables alike, recursively); any other part only as the same object or by an
    equality that holds, and a part that cannot be compared counts as different."""
    try:
        return _same(a, b, {})
    except RecursionError:
        return False


# ----------------------------------------------------------------------------
# Recomputation context
# ----------------------------------------------------------------------------


class Context:
    """What a recomputing function receives: the key texts, seeded generators and the run's shared draws."""

    def __init__(self, figure: Figure, texts: Mapping, cache: dict):
        self.figure = figure
        self.texts = texts
        self._cache = cache
        self.seeds: list[int] = []
        self._streams: set[str] = set()

    def text(self, key: str, field: str | None = None) -> str:
        return field_text(self.texts, key, field)

    def numbers(self, key: str, field: str | None, anchor: str) -> list[Decimal]:
        """The numbers of an anchored passage, which must occur exactly once, with the signs the text gives them
        (-0.3 in 'rho = -0.3'; 0.10 in 'level-0.10' and 0.96 in '0.95-0.96'): the numbers in the keys."""
        locate(self.texts, key, field, anchor)
        return [-printed_value(anchor[a:b]) if sign else printed_value(anchor[a:b])
                for a, b, sign in _number_spans(anchor)]

    def rng(self, label: str | None = None) -> np.random.Generator:
        """A generator seeded from the figure's id (and ``label``): ``common.rng('arithmetic.<id>[.<label>]')``; one
        call per label and figure (a second one would give the same stream, so it raises HarnessError)."""
        lab = f"arithmetic.{self.figure.id}" + (f".{label}" if label else "")
        if lab in self._streams:
            call = f"ctx.rng({label!r})" if label else "ctx.rng()"
            raise HarnessError(f"{call} is called twice in figure {self.figure.id}: both calls give one stream; give "
                               f"each stream its own label")
        self._streams.add(lab)
        seed = common.seed_for(lab)
        self.seeds.append(seed)
        return np.random.default_rng(seed)

    def shared(self, label: str, fn: Callable[[np.random.Generator], object]):
        """``fn(rng)`` computed once per run from ``common.rng('arithmetic.shared.<label>')``; a label names one
        computation, and the harness refuses a label used with two different ones (:func:`same_computation`).  The
        seed is listed before ``fn`` runs, as ``ctx.rng`` lists its own, so that the record of a computation that
        raises lists it too."""
        lab = f"arithmetic.shared.{label}"
        if lab in self._cache:
            fn0, value, seed = self._cache[lab]
            if not same_computation(fn, fn0):
                raise HarnessError(f"shared label {label!r} names two different computations")
            self.seeds.append(seed)
            return value
        seed = common.seed_for(lab)
        self.seeds.append(seed)                 # before fn runs: a computation that raises lists its seed too
        value = fn(np.random.default_rng(seed))
        self._cache[lab] = (fn, value, seed)
        return value


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------


def _jsonable(v):
    """A JSON value: finite floats, ints and strings (Decimal and Fraction as strings); NaN and inf as null."""
    if v is None or isinstance(v, (str, bool, int)):
        return v
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(float(v)) else None
    return str(v)


@dataclass
class Record:
    """The outcome of one figure: its table row, its recomputation and its verdict."""
    id: str
    module: str
    key: str
    field: str | None
    anchor: str
    kind: str
    op: str | None
    printed: list[str]
    resolution: list[str]
    occurrence: list                    # per printed value: its index among the anchor's equal tokens, or None
    entry: int | None
    role: str | None
    case: str | None
    pinned_inputs: bool
    recomputed: list = dc_field(default_factory=list)
    rounded: list = dc_field(default_factory=list)
    interval: list = dc_field(default_factory=list)
    se: list = dc_field(default_factory=list)
    draws: list = dc_field(default_factory=list)
    method: list = dc_field(default_factory=list)
    seeds: list[int] = dc_field(default_factory=list)
    seconds: float = 0.0
    verdict: str = "error"              # one of VERDICTS
    message: str = ""
    flag: str | None = None             # misses / meets / undecided (figures with a role)
    flag_check: str | None = None       # consistent, missing flag, undecided, listed but meets, ...

    def as_dict(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        for k in ("recomputed", "se"):
            d[k] = [_jsonable(x) for x in d[k]]
        d["interval"] = [None if iv is None else [_jsonable(x) for x in iv] for iv in d["interval"]]
        d["rounded"] = [_jsonable(x) for x in d["rounded"]]
        d["seconds"] = round(self.seconds, 3)
        return d

    def line(self) -> str:
        """One line for a failure: key, anchor, printed, recomputed, SE and interval, draws and seeds."""
        where = self.key + (f" {self.field}" if self.field else "")
        shown = []
        for i, v in enumerate(self.recomputed):
            iv = self.interval[i] if i < len(self.interval) else None
            if iv is None:
                shown.append(f"{v!r} (exact)")
            else:
                shown.append(f"{v:.6g} (SE {self.se[i]:.2g}; 95% {iv[0]:.6g}-{iv[1]:.6g}; {self.draws[i]:,} draws)"
                             if self.se[i] is not None else
                             f"{v:.6g} (95% {iv[0]:.6g}-{iv[1]:.6g}; {self.draws[i]:,} draws)")
        occ = self.occurrence or [None] * len(self.printed)
        printed = (self.op + " " if self.op else "") + "-".join(
            p if k is None else f"{p} (occurrence {k})" for p, k in zip(self.printed, occ))
        out = (f"{self.verdict}: {self.id} [{where}] anchor {self.anchor!r}: printed {printed}; "
               f"recomputed {', '.join(shown) or 'nothing'}")
        if self.seeds:
            out += f"; seeds {self.seeds}"
        return out + (f"; {self.message}" if self.message else "")


def _normalise(raw, fig: Figure) -> tuple:
    """The recomputation as one result per printed value; ValueError on a result of the wrong kind."""
    items = tuple(raw) if isinstance(raw, (tuple, list)) else (raw,)
    if len(items) != len(fig.printed):
        raise ValueError(f"{len(fig.printed)} printed value(s) need as many results, got {len(items)}")
    out = []
    for r in items:
        if _is_number(r):
            r = Exact(r)
        if isinstance(r, Exact):
            if fig.kind == "monte_carlo":
                raise ValueError("a monte_carlo figure needs a MonteCarlo result")
            I.as_fraction(r.value)                      # finite number
        elif isinstance(r, MonteCarlo):
            if fig.kind == "exact":
                raise ValueError("an exact figure needs an exact result")
            vals = (r.estimate, r.lower, r.upper)
            if not all(math.isfinite(float(v)) for v in vals) or not r.lower <= r.estimate <= r.upper:
                raise ValueError(f"Monte Carlo result {vals} is not a finite estimate inside its interval")
            if not isinstance(r.draws, (int, np.integer)) or r.draws < fig.min_draws:
                raise ValueError(f"{r.draws} draws, fewer than the {fig.min_draws:,} the figure needs")
        else:
            raise ValueError(f"a result is an Exact, a MonteCarlo or a number, not {type(r).__name__}")
        out.append(r)
    return tuple(out)


def _agrees(fig: Figure, i: int, r) -> tuple[bool, str]:
    """The comparison rule for printed value ``i`` and its result ``r``."""
    p = fig.printed[i]
    res = fig.resolution[i]
    if fig.kind == "bound":
        b = Fraction(printed_value(p))
        if isinstance(r, Exact):
            # the value itself or its rounding: rounding is monotone and fixes the printed limit, so for <= and >=
            # the rounding decides and for < and > the value
            v = I.as_fraction(r.value)
            got = I.round_half_up(r.value, res)
            ok = _satisfies(fig.op, v, v, b) or _satisfies(fig.op, Fraction(got), Fraction(got), b)
            return ok, "" if ok else f"neither the value nor its rounding {got} at {res} satisfies {fig.op} {p}"
        lo, hi = _bounds(r)
        ok = _satisfies(fig.op, lo, hi, b)
        return ok, "" if ok else f"the interval does not satisfy {fig.op} {p}"
    if isinstance(r, Exact):
        got = I.round_half_up(r.value, res)
        ok = got == printed_value(p)
        return ok, "" if ok else f"rounds to {got} at {res}, printed {p}"
    a, b, a_closed, b_closed = I.half_up_interval(printed_value(p), res)
    lo, hi = _bounds(r)
    ok = (hi >= a if a_closed else hi > a) and (lo <= b if b_closed else lo < b)
    return ok, "" if ok else f"no value of the interval rounds to {p} at {res}"


def _flag_status(role: str, results: tuple) -> str:
    t = THRESHOLDS[role]
    v = Fraction(t.value)
    states = []
    for r in results:
        lo, hi = _bounds(r)
        if t.misses_when == "below":
            states.append("misses" if hi < v else "meets" if lo >= v else "undecided")
        else:
            states.append("misses" if lo > v else "meets" if hi <= v else "undecided")
    return "misses" if "misses" in states else "undecided" if "undecided" in states else "meets"


def evaluate(fig: Figure, texts: Mapping, cache: dict | None = None) -> Record:
    """Locate, recompute and compare one figure (a figure that cannot be evaluated gets verdict 'error'; one that
    reads pinned inputs while their table does not exist is located but not recomputed: 'not run')."""
    rec = Record(fig.id, fig.module, fig.key, fig.field, fig.anchor, fig.kind, fig.op, list(fig.printed),
                 [str(r) for r in fig.resolution], list(fig.occurrence or (None,) * len(fig.printed)), fig.entry,
                 fig.role, fig.case, fig.pinned_inputs)
    try:
        locate(texts, fig.key, fig.field, fig.anchor)
    except AnchorError as e:
        rec.message = str(e)
        return rec
    if fig.pinned_inputs and not pinned_table().exists():
        rec.verdict, rec.message = NOT_RUN, NOT_RUN_REASON
        return rec
    ctx = Context(fig, texts, {} if cache is None else cache)
    t0 = time.perf_counter()
    try:
        raw = fig.recompute(ctx)
    except Exception as e:  # noqa: BLE001 - a failing recomputation is reported with the figure, not raised
        tb = traceback.extract_tb(e.__traceback__)
        at = f" at {Path(tb[-1].filename).name}:{tb[-1].lineno}" if tb else ""
        rec.seeds, rec.seconds = list(ctx.seeds), time.perf_counter() - t0
        rec.message = public_text(f"recomputation raised {type(e).__name__}: {e}{at}")
        if not fig.pinned_inputs and PINNED_TABLE in rec.message and not pinned_table().exists():
            rec.message += UNDECLARED_PINNED
        return rec
    rec.seeds, rec.seconds = list(ctx.seeds), time.perf_counter() - t0
    msgs = []
    agree = True
    try:
        results = _normalise(raw, fig)
        if not ctx.seeds and any(isinstance(r, MonteCarlo) for r in results):
            raise ValueError("a Monte Carlo result draws its fixed seeds through ctx.rng or ctx.shared, and this "
                             "recomputation drew none")
        for i, r in enumerate(results):
            ok, why = _agrees(fig, i, r)
            agree &= ok
            if why:
                msgs.append(f"{fig.printed[i]}: {why}" if len(results) > 1 else why)
    except (ValueError, TypeError, ArithmeticError) as e:
        rec.message = f"result: {e}"
        return rec
    for i, r in enumerate(results):
        exact = isinstance(r, Exact)
        rec.recomputed.append(float(I.as_fraction(r.value)) if exact else float(r.estimate))
        rec.interval.append(None if exact else [float(r.lower), float(r.upper)])
        rec.se.append(None if exact or r.se is None else float(r.se))
        rec.draws.append(None if exact else int(r.draws))
        rec.method.append("exact" if exact else r.method)
        if fig.kind == "bound" and not exact:
            rec.rounded.append(None)                # a Monte Carlo interval meets a bound unrounded
        else:
            rec.rounded.append(str(I.round_half_up(r.value if exact else r.estimate, fig.resolution[i])))
    rec.verdict = "agrees" if agree else "changed"
    if fig.role is not None:
        rec.flag = _flag_status(fig.role, results)
        if rec.flag == "undecided" and rec.verdict == "agrees":
            rec.verdict = "undecided"
            msgs.append(f"the interval straddles the {fig.role} threshold {THRESHOLDS[fig.role].value}")
    rec.message = "; ".join(msgs)
    return rec


# ----------------------------------------------------------------------------
# Flag consistency
# ----------------------------------------------------------------------------


def threshold_problems(texts: Mapping) -> list[str]:
    """The thresholds of :data:`THRESHOLDS` must be stated by the text of ``sim.replicate_policy``."""
    probs = []
    for anchor in dict.fromkeys(t.anchor for t in THRESHOLDS.values()):
        try:
            locate(texts, POLICY, None, anchor)
        except AnchorError as e:
            probs.append(f"threshold: {e}")
    return probs


def check_flags(reg: Registry, records: list[Record], texts: Mapping) -> list[str]:
    """The flag-consistency check of one module's figures against its entries' lists; sets ``flag_check``."""
    probs: list[str] = []
    role_recs = [r for r in records if r.role is not None]
    if role_recs or reg.flag_lists:
        probs += threshold_problems(texts)
    by_entry: dict[int, list[Record]] = {}
    for r in role_recs:
        by_entry.setdefault(r.entry, []).append(r)
    for entry in sorted(set(by_entry) - set(reg.flag_lists)):
        for r in by_entry[entry]:
            r.flag_check = "no flag lists"
        probs.append(f"entry {entry}: figures with a role but no flag lists ({by_entry[entry][0].id}, ...)")
    for entry, fl in sorted(reg.flag_lists.items()):
        for name in FLAG_LISTS:
            for case, anchor in getattr(fl, name).items():
                try:
                    locate(texts, fl.key, fl.field, anchor)
                except AnchorError as e:
                    probs.append(f"entry {entry} {name} case {case!r}: {e}")
        recs = by_entry.get(entry, [])
        for r in recs:
            own = THRESHOLDS[r.role].flag_list
            lists = fl.list_of(r.case)
            if r.flag is None:
                r.flag_check = "not evaluated"
            elif lists and own not in lists:
                r.flag_check = "wrong list"
                probs.append(f"entry {entry}: {r.id} ({r.role}) has case {r.case!r} in {lists[0]}, not {own}")
            elif r.flag == "misses" and not lists:
                r.flag_check = "missing flag"
                probs.append(f"entry {entry}: {r.id} misses the {r.role} threshold "
                             f"{THRESHOLDS[r.role].value} but case {r.case!r} is not in {own}")
            elif r.flag == "undecided":
                r.flag_check = "undecided"
                if r.verdict != "undecided":            # an agreeing figure already fails as 'undecided'
                    probs.append(f"entry {entry}: {r.id} is undecided against the {r.role} threshold "
                                 f"{THRESHOLDS[r.role].value}")
            else:
                r.flag_check = "consistent"
        for name in FLAG_LISTS:
            for case in getattr(fl, name):
                mine = [r for r in recs if r.case == case]
                if not mine:
                    probs.append(f"entry {entry}: {name} case {case!r} has no figure with a role")
                    continue
                states = {r.flag for r in mine}
                if None in states or "misses" in states or "undecided" in states:
                    continue                # errors and undecided figures are reported on their own
                for r in mine:
                    r.flag_check = "listed but meets"
                probs.append(f"entry {entry}: {name} case {case!r} lists figures that meet their threshold "
                             f"({', '.join(r.id for r in mine)})")
    return probs


# ----------------------------------------------------------------------------
# Entry modules
# ----------------------------------------------------------------------------


def entry_module_names(path: Path | str | None = None) -> list[str]:
    """The entry modules ``entries_*`` of the package (or of directory ``path``), without importing them."""
    return sorted(m.name for m in pkgutil.iter_modules([str(path or PACKAGE_DIR)])
                  if m.name.startswith(ENTRY_PREFIX))


def load_registry(module) -> Registry:
    """The registry that an entry module fills (a module name of this package, or a module object)."""
    mod = importlib.import_module(f"{__package__}.{module}") if isinstance(module, str) else module
    name = mod.__name__.rsplit(".", 1)[-1]
    register = getattr(mod, "register", None)
    if not callable(register):
        raise RegistrationError(f"{name} defines no register(reg)")
    reg = Registry(name)
    register(reg)
    return reg


def cross_module_problems(registries: Iterable[Registry]) -> list[str]:
    """Rules over all entry modules: ids unique, an entry's lists declared once and with its role figures."""
    probs: list[str] = []
    seen: dict[str, str] = {}
    lists: dict[int, str] = {}
    roles: dict[int, set[str]] = {}
    for reg in registries:
        for fid, fig in reg.figures.items():
            if fid in seen:
                probs.append(f"figure {fid!r} is registered by {seen[fid]} and {reg.module}")
            seen.setdefault(fid, reg.module)
            if fig.role is not None:
                roles.setdefault(fig.entry, set()).add(reg.module)
        for entry in reg.flag_lists:
            if entry in lists:
                probs.append(f"the flag lists of entry {entry} are declared by {lists[entry]} and {reg.module}")
            lists.setdefault(entry, reg.module)
    for entry, mods in sorted(roles.items()):
        if entry in lists and mods - {lists[entry]}:
            probs.append(f"entry {entry}: figures with a role in {sorted(mods - {lists[entry]})}, its flag lists "
                         f"in {lists[entry]}")
    return probs


# ----------------------------------------------------------------------------
# Key source
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class KeySource:
    kind: str                       # 'prespecified' or 'key_dir'
    texts: Mapping[str, object]     # '<section>.<key>' -> text
    location: str                   # 'common.PRESPECIFIED' or the name of the key directory (no path)
    sha256: Mapping[str, str]       # key file -> SHA-256, and the F1 hash of PRESPECIFIED

    def describe(self) -> dict:
        return {"kind": self.kind, "location": self.location, "sha256": dict(self.sha256), "keys": len(self.texts)}


def f1_written() -> bool:
    """Whether PRESPECIFIED holds the F1 sections (``pending_f1`` empty)."""
    return not common.PRESPECIFIED.get("pending_f1")


def prespecified_texts() -> dict:
    return {f"{sec}.{k}": v for sec, d in common.PRESPECIFIED.items() if isinstance(d, dict) for k, v in d.items()}


def read_key_dir(path: Path | str) -> tuple[dict, dict]:
    """``({key: text}, {file name: SHA-256})`` of the drafted key files ``keys_*.json`` of ``path`` (each hashed from
    the bytes it is parsed from); HarnessError listing every problem."""
    files = sorted(Path(path).glob("keys_*.json"))
    if not files:
        raise HarnessError(f"no keys_*.json file in {path}")
    texts: dict = {}
    where: dict[str, str] = {}
    sha: dict[str, str] = {}
    probs: list[str] = []
    for f in files:
        raw = f.read_bytes()
        sha[f.name] = hashlib.sha256(raw).hexdigest()
        try:
            obj = json.loads(raw.decode("utf-8"))
        except ValueError as e:
            probs.append(f"{f.name}: not JSON ({e})")
            continue
        items = obj.get("keys") if isinstance(obj, dict) else None
        if not isinstance(items, list):
            probs.append(f"{f.name}: no list 'keys'")
            continue
        for it in items:
            if not isinstance(it, dict) or "key" not in it or "text" not in it:
                probs.append(f"{f.name}: a 'keys' item without key and text")
            elif it["key"] in texts:
                probs.append(f"{f.name}: key {it['key']} also in {where[it['key']]}")
            else:
                texts[it["key"]], where[it["key"]] = it["text"], f.name
    if probs:
        raise HarnessError("; ".join(probs))
    return texts, sha


def resolve_key_source(env: Mapping | None = None) -> tuple[KeySource | None, str]:
    """The key source and, when there is none, why (see the module docstring)."""
    env = os.environ if env is None else env
    key_dir = str(env.get(KEY_DIR_ENV, "")).strip()
    if f1_written():
        if key_dir:
            raise HarnessError(f"{KEY_DIR_ENV} is set, but PRESPECIFIED holds the F1 sections; the arithmetic test "
                               f"then reads PRESPECIFIED only: unset {KEY_DIR_ENV}")
        h = common.prespecified_hash(common.FREEZE_SECTIONS["F1"])
        return KeySource("prespecified", prespecified_texts(), "common.PRESPECIFIED", {"F1 sections": h}), ""
    if not key_dir:
        return None, (f"the F1 keys are not in PRESPECIFIED yet; set {KEY_DIR_ENV} to the directory of the "
                      f"drafted key files to run the test before they are")
    if not Path(key_dir).is_dir():
        return None, f"{KEY_DIR_ENV} names no directory (the drafted key files are absent)"
    drafted, sha = read_key_dir(key_dir)
    texts = prespecified_texts()            # the keys PRESPECIFIED already holds; none of the drafted ones
    both = sorted(set(texts) & set(drafted))
    if both:
        raise HarnessError(f"drafted keys already in PRESPECIFIED: {', '.join(both)}")
    texts.update(drafted)
    sha["PRESPECIFIED before F1"] = common.prespecified_hash(common.FREEZE_SECTIONS["F1"])
    # the directory by its name only: the report records no absolute path, and the files by their SHA-256
    return KeySource("key_dir", texts, Path(os.path.abspath(key_dir)).name, sha), ""


def report_path(default_dir: Path | str, env: Mapping | None = None) -> Path:
    """The JSON report: the path of ``SAGMB_ARITHMETIC_REPORT``, else ``<default_dir>/arithmetic_report.json``."""
    env = os.environ if env is None else env
    p = str(env.get(REPORT_ENV, "")).strip()
    return Path(p) if p else Path(default_dir) / REPORT_NAME


# ----------------------------------------------------------------------------
# The code a run reads
# ----------------------------------------------------------------------------


def code_key(path) -> str:
    """The key of a code file in the report: its path relative to the repository, with '/'
    (``tests/sagmb/sim_arithmetic/entries_e03.py``, ``src/sagmb/common.py``); a file outside the repository (a
    test's synthetic module) by its name, so that the report records no absolute path."""
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.name


def file_sha256(path) -> str | None:
    """The SHA-256 of a file's bytes; None when it cannot be read (gone, or no file)."""
    try:
        return common.sha256_file(Path(path))
    except OSError:
        return None


def run_code_paths() -> list[Path]:
    """The files of code that every run reads, at call time: this harness and the repository modules that the
    recomputations import (``REPOSITORY_CODE`` in the ``sagmb`` package that the run imported: every ``*.py`` file
    of src/sagmb/sim/, also one that no recomputation imports, src/sagmb/data/pinning.py and src/sagmb/common.py)."""
    pkg = Path(common.__file__).resolve().parent
    out = [Path(__file__).resolve()]
    for rel in REPOSITORY_CODE:
        p = pkg / rel
        out += sorted(f for f in p.rglob("*.py") if f.is_file()) if p.is_dir() else [p]
    return out


def package_imports(path) -> set[str]:
    """The modules of this package that the source at ``path`` imports, by name: ``import sim_arithmetic.<name>``,
    ``from sim_arithmetic import <name>``, ``from sim_arithmetic.<name> import ...`` and the relative forms
    (``from . import <name>``, ``from .<name> import ...``), wherever they stand in the source (an import inside a
    function too); a name that no module of the package has is dropped by :func:`module_file`.  An empty set when
    the source cannot be read or parsed."""
    try:
        tree = ast.parse(Path(path).read_bytes())
    except (OSError, SyntaxError, ValueError, RecursionError):
        return set()
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            heads = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level <= 1:
            # absolute, or relative to the package (an entry module is a module of the package itself)
            base = node.module if node.level == 0 else ".".join(filter(None, (__package__, node.module)))
            heads = [base] + [f"{base}.{a.name}" for a in node.names]
        else:
            continue
        for h in heads:
            parts = h.split(".")
            if len(parts) > 1 and parts[0] == __package__ and parts[1].isidentifier():
                out.add(parts[1])
    return out


def module_file(name: str) -> Path | None:
    """The file of module ``name`` of this package (a module of the package itself, as the entry modules are), as the
    import system finds it (``importlib.util.find_spec``, which imports no module of the package for such a name);
    None for a name that no module has, a dotted name, or a module without a file."""
    if not isinstance(name, str) or not name.isidentifier():
        return None
    try:
        spec = importlib.util.find_spec(f"{__package__}.{name}")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.has_location or not spec.origin:
        return None
    return Path(spec.origin) if os.path.isfile(spec.origin) else None


def entry_code_paths(module) -> list[Path]:
    """The files of an entry module (a name of this package or a module object) and of the modules of this package
    that it imports, directly or through another one (``entries_e12`` imports ``entries_e11``, and every entry
    module the harness), each once, in the order found; none for a module without a file (a test's synthetic
    module, a name that no module of the package has)."""
    if isinstance(module, str):
        first = module_file(module)
    else:
        f = getattr(module, "__file__", None)
        first = Path(f) if isinstance(f, str) and os.path.isfile(f) else None
    out: list[Path] = []
    todo = [first] if first is not None else []
    while todo:
        p = todo.pop(0).resolve()
        if p not in out:
            out.append(p)
            todo += [q for q in map(module_file, sorted(package_imports(p))) if q is not None]
    return out


def imported_files(names: Iterable[str]) -> set[Path]:
    """The files of the modules of ``sys.modules`` named ``names``, resolved; their ``__file__`` is read without
    attribute hooks (``inspect.getattr_static``), which would run a lazily loaded module or import another one, and a
    module without a file (built in, a placeholder that is no module, a name no longer in sys.modules) adds none."""
    out: set[Path] = set()
    for name in names:
        f = inspect.getattr_static(sys.modules.get(name), "__file__", None)
        if isinstance(f, str):
            try:
                out.add(Path(f).resolve())
            except (OSError, RuntimeError, ValueError):
                continue
    return out


# ----------------------------------------------------------------------------
# A run
# ----------------------------------------------------------------------------


@dataclass
class ModuleResult:
    module: str
    records: list[Record]
    problems: list[str]

    @property
    def failures(self) -> list[str]:
        """One line per figure that was run and does not agree ('not run' fails nothing) and per flag problem."""
        return [r.line() for r in self.records if r.verdict not in PASSING] + [f"flags: {p}" for p in self.problems]


class Run:
    """One run of the arithmetic test on a key source: shared draws, every record, every flag problem, the rules
    over the modules it checked and the code it read."""

    def __init__(self, source: KeySource):
        self.source = source
        self.cache: dict = {}
        self.results: list[ModuleResult] = []
        self.registries: dict[str, Registry] = {}
        self.load_errors: dict[str, str] = {}
        # code_key -> SHA-256 when the run first reached the file, or when a load or a check last imported its module
        self.code_files: dict[str, str | None] = {}
        self._hash_code(run_code_paths())

    def _hash_code(self, paths: Iterable[Path]) -> None:
        """The SHA-256 of every file of ``paths`` that the run has not hashed yet (a file whose module a load or a
        check imports anew is hashed again there, :meth:`load`, :meth:`check`)."""
        for p in paths:
            key = code_key(p)
            if key not in self.code_files:
                self.code_files[key] = file_sha256(p)

    def load(self, module) -> Registry:
        """``load_registry(module)``, recording a module that fails to import or register for the report.  Once the
        import is done (also when it fails): the SHA-256 of the module's file and of the modules of this package
        that it imports (:func:`entry_code_paths`) that the run has not hashed yet, and again that of each of these
        files and of the repository modules (:func:`run_code_paths`) whose module this load imported
        (:func:`imported_files`), since such a module runs from the bytes of this import: a module whose earlier
        import failed (a failed import keeps no module, so that this load imported the file anew) or a repository
        module that no earlier load imported.  A module that the load names and that was not imported before it is
        read anew, also when its import fails again: the record holds the bytes of this attempt, whose error
        ``load_errors`` holds (a module of this package that fails with it keeps its hash, since whether the failed
        import reached it is not known)."""
        before = set(sys.modules)
        try:
            return load_registry(module)
        except Exception as e:  # noqa: BLE001 - recorded for the report, then raised
            name = module if isinstance(module, str) else module.__name__.rsplit(".", 1)[-1]
            self.load_errors[name] = public_text(f"{type(e).__name__}: {e}")
            raise
        finally:
            paths = entry_code_paths(module)
            self._hash_imported(before, paths)
            if paths and isinstance(module, str) and f"{__package__}.{module}" not in before:
                # this load read the module's file anew, also when its import failed (a failed import keeps no
                # module): the record holds the bytes of this attempt, whose error load_errors holds
                self.code_files[code_key(paths[0])] = file_sha256(paths[0])
            self._hash_code(paths)

    def _hash_imported(self, before: set, paths: Iterable[Path]) -> None:
        """Hash again each file of ``paths``, of :func:`run_code_paths` and of every module of this package whose
        module was imported since ``before`` (a snapshot of ``sys.modules``; :func:`imported_files`): such a module
        runs from the bytes of that import, also one that the file of the entry module no longer names (an edit after
        its load)."""
        names = set(sys.modules) - before
        fresh = imported_files(names)
        ours = imported_files(n for n in names if n.startswith(f"{__package__}."))  # what ran, not what a file names
        for p in (*run_code_paths(), *paths, *sorted(ours)):  # by file, not by key: a file outside the repository is
            if p.resolve() in fresh:                    # keyed by its name, which a third-party file can share
                self.code_files[code_key(p)] = file_sha256(p)

    def check(self, reg: Registry) -> ModuleResult:
        """Evaluate every figure of a module's registry, in registration order, and check its flags.  A recomputation
        that imports a module inside its function imports it here, not at the load: the file of such a module (of
        this package or of the repository) is hashed again, as :meth:`load` does.  A module is checked once per run:
        a second check would repeat its records in the report, which :func:`cross_module_problems` (one registry per
        module name) cannot see, so it raises :class:`HarnessError`."""
        if reg.module in self.registries:
            raise HarnessError(f"{reg.module} is already checked in this run")
        self.registries[reg.module] = reg
        before = set(sys.modules)
        try:
            records = [evaluate(f, self.source.texts, self.cache) for f in reg.figures.values()]
        finally:
            self._hash_imported(before, entry_code_paths(reg.module))
        res = ModuleResult(reg.module, records, check_flags(reg, records, self.source.texts))
        self.results.append(res)
        return res

    def report(self) -> dict:
        """The JSON report: the rule, the key source, the pinned-input table, the code that ran (git head and dirty
        flag, and the SHA-256 of every file of it by repository-relative path, sorted), every record and the counts
        per verdict, the flag problems, the rules over the checked modules (an id that two of them register gives two
        records drawn from the same seeds), the entry modules of the package and those that failed to load.  It
        holds no absolute path."""
        records = [r for m in self.results for r in m.records]
        counts = {v: sum(r.verdict == v for r in records) for v in VERDICTS}
        return {"format": REPORT_FORMAT, "rule": COMPARISON_RULE, "min_draws": MIN_DRAWS,
                "thresholds": {k: str(t.value) for k, t in THRESHOLDS.items()},
                "source": self.source.describe(), "pinned_table": pinned_table_state(), "code": common.git_state(),
                "code_files": dict(sorted(self.code_files.items())),
                "entry_modules": entry_module_names(), "modules": [m.module for m in self.results],
                "load_errors": [{"module": m, "error": e} for m, e in self.load_errors.items()], "counts": counts,
                "flag_problems": [{"module": m.module, "problem": p} for m in self.results for p in m.problems],
                "cross_module_problems": cross_module_problems(self.registries.values()),
                "records": [r.as_dict() for r in records]}

    def write(self, path: Path | str) -> Path:
        common.write_json(self.report(), Path(path))
        return Path(path)
