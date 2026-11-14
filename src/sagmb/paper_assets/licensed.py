"""Licensed sentences of the result slots: parser, guard and exactly-one enumeration (``shared.wording_rule``).

    cd repo && PYTHONPATH=src python -m sagmb.paper_assets.licensed check                # keys of PRESPECIFIED
    cd repo && PYTHONPATH=src python -m sagmb.paper_assets.licensed check --key-dir DIR  # drafted key files

The outcome sentences of the four components are the keys ``cond.licensed_sentences`` (C1),
``leadlag.licensed_sentences`` (C2), ``motifs.licensed_sentences`` (C3) and ``assoc.licensed_sentences`` (C4):
JSON arrays of ``{id, kind, slot, condition, sentence}`` with the optional member ``outcome_independent``
(true only, and only on a sentence whose condition is ``True``).  An id is unique within its key and is not a key
name; ``kind`` is ``simulation`` or ``application``; a slot is a name of letters, digits and underscores.  The
module row ``pa_wording_exactly_one`` of the decision log names the check that this module implements.

Conditions
----------
A condition (and a joint constraint) is a Python expression whose only names are the macro references
``{nName}``/``{wName}`` of ``prose_numbers``, with numeric and quoted literals, ``True``, ``False``, ``and``,
``or``, ``not``, the comparisons ``== != < <= > >=`` and ``in``/``not in`` over a tuple of literals
(:func:`grammar_problem`).  It is evaluated as ``prose_numbers._eval`` evaluates a wording case: strings stay
strings, every other value becomes a float, no builtins; so a comparison with NaN is false (and ``!=`` true).

Declared domains
----------------
Every macro that a condition reads has a declared value domain, stated once, in the text of the key that binds
it, on a line that begins ``- condition-macro domains: ``: ``'; '``-separated entries of one or more references
``{name}`` (``', '``-separated), then `` in `` and either a tuple of Python literals (``NaN`` is the
floating-point not-a-number; a quoted member that contains ``<...>`` stands for every string of the form it names,
each placeholder matching any non-empty string, and is not itself a value) or a closed interval ``[a, b]``
(``-inf``/``inf`` allowed, as bounds and not as values: an interval holds finite numbers only, so ``[0, inf]`` is
every finite number from 0 up), followed by `` integers`` for a count and `` or NaN`` when NaN is a value; an
interval holds at least one finite number, and one of a count at least one integer.  A line that begins ``- joint
constraints: `` holds ``'; '``-separated conditions that hold in every outcome (or ``none``).  Both lines are read
from every key text except the four sentence keys (:func:`parse_declarations`).  A number macro (``n``) has a
numeric or boolean domain (either may hold NaN), a wording macro (``w``) a set of strings.

The guard and the enumeration
-----------------------------
:func:`guard` takes the macro values of one outcome and returns the selected sentence of every slot.  It raises
:class:`GuardError`, listing every problem, on a missing value, a value outside its declared domain (NaN only where
declared; -inf and inf in no interval, since they are its bounds; booleans and numbers kept apart), a violated
joint constraint (every constraint whose macros all have a value, also one that applies to no slot; a constraint
that names a condition macro needs values for all its macros), a slot with no or several true conditions (or a
condition that cannot be evaluated), and a selected sentence that prints a macro whose value is NaN, an infinite
number, a boolean or ``'none'`` (``prose_numbers.fmt_tex`` prints finite numbers only).  So an infinite value of a
macro with an interval domain is refused as outside that domain and, where a selected sentence prints it, as
printing too; an infinite value of a printed macro without a declared domain is refused as printing.

:func:`enumerate_slots` checks, slot by slot, that exactly one condition holds on every assignment of the declared
domains of the macros that the slot's conditions read, in two passes over points of those domains: a set as
declared, a template member by one filled instance that the slot names nowhere and by the instances that the slot's
comparisons name; an interval at, between and beyond the numeric literals that the slot compares the macro (or a
macro compared with it) with, at its finite bounds when the slot names no literal, integers for a count, and NaN
where declared (never at -inf or inf).  A boolean compares as 1 or 0, so a comparison or ``not`` compared with a
macro lends 0 and 1 to it, and a macro read as a truth value is compared with 0.  Interval macros compared with each
other (directly or through one another) share their points, with as many points in every gap as there are such
macros, the integers that a count among them takes splitting the gaps of the others, so that every order and tie
between them is enumerated (an interval of one point, such as ``[0.0375, 0.0375]``, only lends its value).  Wording
macros compared with each other (directly or through one another) take the strings that the comparisons of any of
them name and the members of each other's sets, wherever their own domain holds them, and a template member by as
many filled instances as there are such macros with a template member, the same instances for each, so that they
can tie and differ at strings that the slot names nowhere; macros with a template member that are compared with
each other (directly or through others with one) must share a template member, since whether instances of two
different ones can coincide is not decided.  A joint constraint applies to a slot that reads every macro it names;
assignments that violate one are not admissible.

The two passes differ in the comparisons that their points come from.  The first pass is the one that
``shared.wording_rule`` describes, from the comparisons of the slot's conditions, and its counts of admissible
assignments are the reported ones.  It splits the domains into regions on which every comparison of the conditions
keeps its truth value and tries each region at one point (per order of the compared macros), so it meets every
combination of truth values of the conditions that the domains allow; it is exact when the applied joint
constraints keep their truth values on these regions too, but a constraint that compares a macro with a literal
that the conditions do not name, or macros that they do not compare, can exclude the point of a region and admit
other assignments of it, which the first pass then never tries (and a slot all of whose points the constraints
exclude fails, although other assignments can be admissible).  The second pass, with constraint points, takes the
comparisons of the joint constraints applied to the slot as the slot's own (their numeric literals are breakpoints,
the macros that they compare with each other join one group, the strings that they name are named strings), so
that every condition and every applied constraint keeps its truth value on each of its regions: a region is
admissible at its point exactly when it is admissible throughout, and exactly one true condition at the admissible
points of this pass is exactly one true condition on every admissible assignment.  A slot passes only when both
passes do.  A pass fails when an admissible assignment has no or several true conditions, when a condition or
constraint cannot be evaluated at an assignment, when none of its points is admissible, or when it is not
enumerated (too many assignments, or template members compared with each other that share none); it also fails
when a selected sentence would print a condition macro at a value that the guard refuses to print
(:func:`unprintable`).  :func:`check` summarises per component and pass.  Two limits hold for both passes: an order
comparison (``<``, ``<=``, ``>``, ``>=``) of a wording macro with a template member sees only the instances above,
so both passes can pass a slot that the guard refuses at an instance that they do not try (compare such a macro
with ``==``, ``!=``, ``in`` or ``not in`` only); and a joint constraint that names a macro that the slot does not
read does not apply, so a pass can try assignments that it excludes (a slot can fail on them, but no gap is hidden
by them).

The functions take the key texts as a mapping from key name to text: :func:`prespecified_texts` after F1,
:func:`key_dir_texts` for the drafted key files (``keys_*.json``: objects with a list ``keys`` of
``{key, text}``) before them.
"""
from __future__ import annotations

import argparse
import ast
import itertools
import json
import math
import numbers
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from . import prose_numbers as PN
from .checker import MACRO_RE

LS_KEYS = {"C1": "cond.licensed_sentences", "C2": "leadlag.licensed_sentences",
           "C3": "motifs.licensed_sentences", "C4": "assoc.licensed_sentences"}
MEMBERS = ("id", "kind", "slot", "condition", "sentence")
OPTIONAL = ("outcome_independent",)
KINDS = ("simulation", "application")
SLOT_RE = re.compile(r"[A-Za-z0-9_]+")
DOM_LINE, JOINT_LINE = "- condition-macro domains: ", "- joint constraints: "
MAX_ASSIGNMENTS = 2_000_000                        # per slot; a larger product is reported, not enumerated
NAN = float("nan")

_NAME = r"\{[nw][A-Z][A-Za-z]*\}"
_SET = r"\((?:[^()'\"]|'[^']*'|\"[^\"]*\")*\)|\[[^\[\]]*\]"
DOM_ENTRY = re.compile(rf"\s*(?P<names>{_NAME}(?:\s*,\s*{_NAME})*)\s+in\s+(?P<set>{_SET})"
                       rf"(?P<int>\s+integers)?(?P<nan>\s+or\s+NaN)?\s*\.?\s*")
PLACEHOLDER = re.compile(r"<[^<>]+>")
_OPS = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn)


class LicensedError(ValueError):
    """Key texts outside the format of ``shared.wording_rule`` (every problem is listed)."""

    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        super().__init__(f"{len(self.problems)} problem(s): " + "; ".join(self.problems[:20]))


@dataclass(frozen=True)
class GuardProblem:
    kind: str           # missing, domain, constraint, error, none true, several true, printing
    where: str          # the macro, the constraint or '<key> / <slot>'
    message: str

    def __str__(self) -> str:
        return f"[{self.kind}] {self.where}: {self.message}"


class GuardError(ValueError):
    """Macro values that the licensed-sentence guard refuses (every problem is listed)."""

    def __init__(self, problems: list[GuardProblem]):
        self.problems = list(problems)
        super().__init__(f"{len(self.problems)} problem(s):\n" + "\n".join(f"    {p}" for p in self.problems[:50]))


class NotEnumerated(ValueError):
    """A slot whose conditions use a construct that the enumeration does not cover (the slot is reported and
    fails)."""


# ----------------------------------------------------------------------------- values
def _is_bool(v) -> bool:
    return isinstance(v, (bool, np.bool_))


def _is_number(v) -> bool:
    return isinstance(v, numbers.Real) and not _is_bool(v)


def _isnan(v) -> bool:
    return _is_number(v) and math.isnan(float(v))


def unprintable(v) -> bool:
    """A value that no selected sentence may print: NaN or another non-finite number (``prose_numbers.fmt_tex``
    prints finite numbers only), a boolean or ``'none'``."""
    return (_is_number(v) and not math.isfinite(float(v))) or _is_bool(v) or (isinstance(v, str) and v == "none")


@lru_cache(maxsize=None)
def _template(member: str) -> re.Pattern | None:
    """The strings a member with ``<...>`` placeholders stands for (each placeholder: any non-empty string)."""
    if not isinstance(member, str) or not PLACEHOLDER.search(member):
        return None
    return re.compile(".+".join(re.escape(p) for p in PLACEHOLDER.split(member)))


def _instance_of(member: str, v: str) -> bool:
    """``v`` is one of the strings that the template ``member`` stands for: of its form, with every placeholder
    filled (the member itself, or a string that still holds one of its placeholders, is not)."""
    t = _template(member)
    return t is not None and bool(t.fullmatch(v)) and not any(p in v for p in PLACEHOLDER.findall(member))


def _filled(member: str, avoid) -> str:
    """An instance of the template ``member`` that is none of the strings ``avoid`` (each placeholder filled with
    X, XX, ...)."""
    for n in itertools.count(1):
        s = PLACEHOLDER.sub("X" * n, member)
        if s not in avoid:
            return s


# ----------------------------------------------------------------------------- key texts
@dataclass(frozen=True)
class Sentence:
    key: str
    id: str
    kind: str
    slot: str
    condition: str
    sentence: str
    outcome_independent: bool = False

    @property
    def macros(self) -> tuple[str, ...]:
        """The macros the condition reads."""
        return tuple(dict.fromkeys(PN.REF.findall(self.condition)))

    @property
    def printed(self) -> tuple[str, ...]:
        """The macros the sentence prints."""
        return tuple(dict.fromkeys(MACRO_RE.findall(self.sentence)))


@dataclass(frozen=True)
class Domain:
    """A declared value domain: a set of literals (``kind`` 'set') or a closed interval of finite numbers (``kind``
    'interval'), whose bounds ``lo`` and ``hi`` may be -inf and inf: they are bounds, not values, so ``[0, inf]``
    holds every finite number from 0 up and no interval holds -inf or inf."""
    kind: str
    values: tuple = ()
    lo: float = -math.inf
    hi: float = math.inf
    integer: bool = False
    nan: bool = False             # NaN is a value (a NaN member of a set, ' or NaN' after an interval)
    key: str = ""                 # the key whose text declares it

    def contains(self, v) -> bool:
        """``v`` is a value of the domain (NaN only where declared; -inf and inf in no interval, since they are its
        bounds; a boolean is never a number, nor vice versa; a template member stands for its filled instances, not
        for itself)."""
        if self.kind == "interval":
            if not _is_number(v):
                return False
            x = float(v)
            if math.isnan(x):
                return self.nan
            return math.isfinite(x) and self.lo <= x <= self.hi and (not self.integer or x.is_integer())
        if isinstance(v, str):
            return any(isinstance(m, str) and (_instance_of(m, v) if _template(m) is not None else m == v)
                       for m in self.values)
        if _is_bool(v):
            return any(isinstance(m, bool) and m == bool(v) for m in self.values)
        if _is_number(v):
            x = float(v)
            if math.isnan(x):
                return self.nan
            return any(_is_number(m) and float(m) == x for m in self.values)
        return False

    def __str__(self) -> str:
        if self.kind == "set":
            return "(" + ", ".join("NaN" if _isnan(m) else repr(m) for m in self.values) + ")"
        lim = [("-" if x < 0 else "") + "inf" if math.isinf(x) else f"{x:g}" for x in (self.lo, self.hi)]
        return f"[{lim[0]}, {lim[1]}]" + (" integers" if self.integer else "") + (" or NaN" if self.nan else "")


@dataclass(frozen=True)
class Constraint:
    text: str
    key: str
    macros: tuple[str, ...]


@dataclass
class Declarations:
    domains: dict[str, Domain]
    constraints: list[Constraint]


def prespecified_texts() -> dict:
    """``{'<section>.<key>': value}`` of ``common.PRESPECIFIED`` (the frozen key texts)."""
    from .. import common
    return {f"{sec}.{k}": v for sec, d in common.PRESPECIFIED.items() if isinstance(d, dict) for k, v in d.items()}


def key_dir_texts(path: Path | str) -> dict:
    """``{key: text}`` of the drafted key files ``keys_*.json`` in ``path``, each an object with a list ``keys``
    of ``{key, text, ...}`` (the other members are the drafters' records and are not read)."""
    files = sorted(Path(path).glob("keys_*.json"))
    if not files:
        raise LicensedError([f"no keys_*.json file in {path}"])
    texts, where, probs = {}, {}, []
    for f in files:
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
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
                continue
            if it["key"] in texts:
                probs.append(f"{f.name}: key {it['key']} also in {where[it['key']]}")
                continue
            texts[it["key"]], where[it["key"]] = it["text"], f.name
    if probs:
        raise LicensedError(probs)
    return texts


# ----------------------------------------------------------------------------- grammar and evaluation
def _refs_as_names(expr: str) -> str:
    return PN.REF.sub(lambda m: "__m_" + m.group(1), expr)


def _literal(node) -> bool:
    if isinstance(node, ast.Constant):
        return type(node.value) in (str, int, float, bool)
    return isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) \
        and type(node.operand.value) in (int, float)


def _node_problem(node) -> str | None:
    if isinstance(node, ast.BoolOp):                      # and, or
        return next((p for p in map(_node_problem, node.values) if p), None)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _node_problem(node.operand)
    if isinstance(node, ast.Compare):
        if isinstance(node.left, ast.Tuple):
            return "a tuple outside 'in'"
        for op, right in zip(node.ops, node.comparators):
            if not isinstance(op, _OPS):
                return f"operator {type(op).__name__}"
            if isinstance(op, (ast.In, ast.NotIn)) != isinstance(right, ast.Tuple):
                return "'in' over something other than a tuple" if isinstance(op, (ast.In, ast.NotIn)) \
                    else "a tuple outside 'in'"
            if isinstance(right, ast.Tuple):
                if not all(_literal(e) for e in right.elts):
                    return "a tuple member that is not a literal"
                continue
            p = _node_problem(right)
            if p:
                return p
        return _node_problem(node.left)
    if isinstance(node, ast.Name):
        return None if node.id.startswith("__m_") else f"name {node.id!r} is not a macro reference"
    if _literal(node):
        return None
    if isinstance(node, ast.Constant):
        return f"literal {node.value!r}"
    if isinstance(node, ast.Tuple):
        return "a tuple outside 'in'"
    return f"node {type(node).__name__}"


def grammar_problem(cond: str) -> str | None:
    """None if ``cond`` is in the condition grammar of ``shared.wording_rule``, else its first problem."""
    try:
        tree = ast.parse(_refs_as_names(cond), mode="eval")
    except SyntaxError as e:
        return f"does not parse ({e.msg})"
    return _node_problem(tree.body)


def evaluate(cond: str, values: Mapping) -> bool:
    """Truth value of a condition or joint constraint for macro ``values``, by the evaluator of prose_numbers."""
    ok, _ = PN._eval(cond, values, "condition")
    return bool(ok)


def _compile(cond: str, names: list[str]):
    """``cond`` as a function of the macros ``names``, in that order, with the globals of prose_numbers._eval;
    call it with values converted as prose_numbers converts them (``prose_numbers._val``)."""
    return eval("lambda " + ", ".join(names) + ": " + PN.REF.sub(r"\1", cond), PN._SAFE)  # noqa: S307 - grammar


# ----------------------------------------------------------------------------- parsing
def _split(s: str, sep: str = "; ") -> list[str]:
    """``s`` split at ``sep`` outside brackets and quoted strings."""
    parts, cur, depth, q, i = [], [], 0, None, 0
    while i < len(s):
        ch = s[i]
        if q:
            cur.append(ch)
            q = None if ch == q else q
            i += 1
            continue
        if ch in "'\"":
            q = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if depth == 0 and s.startswith(sep, i):
            parts.append("".join(cur))
            cur, i = [], i + len(sep)
            continue
        cur.append(ch)
        i += 1
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


def _body(s: str) -> str:
    s = s.strip()
    return s[:-1].strip() if s.endswith(".") else s


def _literal_tuple(src: str) -> list:
    node = ast.parse(src.strip(), mode="eval").body
    vals = []
    for e in (node.elts if isinstance(node, ast.Tuple) else [node]):
        if isinstance(e, ast.Constant) and type(e.value) in (str, int, float, bool):
            vals.append(e.value)
        elif isinstance(e, ast.Name) and e.id == "NaN":
            vals.append(NAN)
        elif isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub) and isinstance(e.operand, ast.Constant) \
                and type(e.operand.value) in (int, float):
            vals.append(-e.operand.value)
        else:
            raise ValueError(f"not a literal: {ast.unparse(e)!r}")
    if not vals:
        raise ValueError("an empty tuple")
    return vals


def _holds_integer(lo: float, hi: float) -> bool:
    """``[lo, hi]`` (``lo <= hi``) holds an integer; an infinite bound holds every integer beyond the other one."""
    if math.isfinite(lo) and math.isfinite(hi):
        return math.ceil(lo) <= math.floor(hi)
    return lo < hi                                  # [inf, inf] and [-inf, -inf] hold none


def _domain(m: re.Match, key: str) -> Domain:
    src = m.group("set")
    if src.startswith("["):
        lims = src[1:-1].split(",")
        if len(lims) != 2:
            raise ValueError(f"the interval {src} needs two limits")
        lo, hi = (float(x.strip()) for x in lims)
        integer = bool(m.group("int"))
        if math.isnan(lo) or math.isnan(hi) or lo > hi or (lo == hi and math.isinf(lo)) \
                or (integer and not _holds_integer(lo, hi)):                 # [inf, inf] holds no finite number
            raise ValueError(f"the interval {src}{' integers' if integer else ''} is empty")
        return Domain("interval", lo=lo, hi=hi, integer=integer, nan=bool(m.group("nan")), key=key)
    vals = _literal_tuple(src)
    if m.group("nan") and not any(_isnan(v) for v in vals):
        vals.append(NAN)
    return Domain("set", values=tuple(vals), integer=bool(m.group("int")), nan=any(_isnan(v) for v in vals), key=key)


def _kind_problem(name: str, d: Domain) -> str | None:
    if name.startswith("w"):
        if d.kind != "set" or not all(isinstance(v, str) for v in d.values):
            return f"{{{name}}} is a wording macro and needs a set of strings, not {d}"
        return None
    if d.kind == "set" and any(isinstance(v, str) for v in d.values):
        return f"{{{name}}} is a number macro and needs numbers, booleans or an interval, not {d}"
    vals = [v for v in d.values if not _isnan(v)]   # NaN may join booleans as well as numbers
    if d.kind == "set" and vals and any(isinstance(v, bool) for v in vals) != all(isinstance(v, bool) for v in vals):
        return f"{{{name}}} mixes booleans and numbers in {d}"
    return None


def parse_declarations(texts: Mapping) -> Declarations:
    """The declared domains and joint constraints of every key text except the four sentence keys."""
    probs, doms, cons = [], {}, []
    for key, text in texts.items():
        if key in LS_KEYS.values() or not isinstance(text, str):
            continue
        for line in text.split("\n"):
            if line.startswith(DOM_LINE):
                body = _body(line[len(DOM_LINE):])
                for ent in ([] if body == "none" else _split(body)):
                    m = DOM_ENTRY.fullmatch(ent)
                    if not m:
                        probs.append(f"{key}: domain entry not in the form: {ent[:90]!r}")
                        continue
                    try:
                        dom = _domain(m, key)
                    except (ValueError, SyntaxError) as e:
                        probs.append(f"{key}: {e} in {ent[:90]!r}")
                        continue
                    for name in PN.REF.findall(m.group("names")):
                        if name in doms:
                            probs.append(f"{key}: {{{name}}} is declared again (first in {doms[name].key})")
                        else:
                            doms[name] = dom
            elif line.startswith(JOINT_LINE):
                body = _body(line[len(JOINT_LINE):])
                for c in ([] if body == "none" else _split(body)):
                    g = grammar_problem(c)
                    if g:
                        probs.append(f"{key}: joint constraint outside the condition grammar ({g}): {c[:90]!r}")
                    else:
                        cons.append(Constraint(c, key, tuple(dict.fromkeys(PN.REF.findall(c)))))
    probs += [p for p in (_kind_problem(n, d) for n, d in doms.items()) if p]
    for c in cons:
        undeclared = [n for n in c.macros if n not in doms]
        if undeclared:
            probs.append(f"{c.key}: joint constraint names macros without a declared domain {undeclared}: "
                         f"{c.text[:90]!r}")
    if probs:
        raise LicensedError(probs)
    return Declarations(doms, cons)


def parse_sentences(texts: Mapping, keys: Iterable[str] | None = None) -> dict[str, list[Sentence]]:
    """The sentences of the licensed-sentence ``keys`` (default: all four), in key order, format-checked."""
    keys = list(LS_KEYS.values()) if keys is None else list(keys)
    probs, out = [], {}
    for key in keys:
        arr = texts.get(key)
        if not isinstance(arr, list):
            probs.append(f"{key}: missing" if arr is None else f"{key}: not a JSON array ({type(arr).__name__})")
            continue
        ids, ss = Counter(), []
        for i, e in enumerate(arr):
            if not isinstance(e, dict) or not set(MEMBERS) <= set(e) <= set(MEMBERS) | set(OPTIONAL):
                probs.append(f"{key}[{i}]: members {sorted(e) if isinstance(e, dict) else type(e).__name__}, "
                             f"not {list(MEMBERS)} (+ {list(OPTIONAL)})")
                continue
            if not all(isinstance(e[m], str) for m in MEMBERS):
                probs.append(f"{key}[{i}]: a member that is not a string")
                continue
            where, cond = f"{key} {e['id']}", e["condition"].strip()
            ids[e["id"]] += 1
            if e["kind"] not in KINDS:
                probs.append(f"{where}: kind {e['kind']!r}")
            if not SLOT_RE.fullmatch(e["slot"]):
                probs.append(f"{where}: slot {e['slot']!r} is not letters, digits and underscores")
            if e["id"] in texts:
                probs.append(f"{where}: the id is a key name")
            g = grammar_problem(cond)
            if g:
                probs.append(f"{where}: condition outside the grammar ({g}): {cond[:90]!r}")
            oi = e.get("outcome_independent")
            if "outcome_independent" in e and oi is not True:
                probs.append(f"{where}: outcome_independent {oi!r} (only true is allowed)")
            elif oi is True and cond != "True":
                probs.append(f"{where}: outcome_independent on a condition that is not True")
            elif oi is not True and cond == "True":
                probs.append(f"{where}: condition True without outcome_independent: true")
            ss.append(Sentence(key, e["id"], e["kind"], e["slot"], cond, e["sentence"], oi is True))
        probs += [f"{key}: id {i!r} used {n} times" for i, n in ids.items() if n > 1]
        out[key] = ss
    if probs:
        raise LicensedError(probs)
    return out


def slots_of(sentences: list[Sentence]) -> dict[str, list[Sentence]]:
    """The sentences grouped by slot (first-appearance order)."""
    out = defaultdict(list)
    for s in sentences:
        out[s.slot].append(s)
    return dict(out)


# ----------------------------------------------------------------------------- guard
def _try(cond: str, values: Mapping) -> tuple[bool | None, str]:
    try:
        return evaluate(cond, values), ""
    except Exception as e:  # noqa: BLE001 - every failure is reported
        return None, f"{type(e).__name__}: {e}"


def _show(names: Iterable[str], values: Mapping) -> str:
    return ", ".join(f"{n}={values.get(n)!r}" for n in names)


def guard(texts: Mapping, values: Mapping, keys: Iterable[str] | None = None) -> dict[str, dict[str, Sentence]]:
    """The selected sentence of every slot of the licensed-sentence ``keys`` (default: all four) for the macro
    ``values`` of one outcome, ``{key: {slot: Sentence}}``; raises :class:`GuardError` on any problem."""
    sentences = parse_sentences(texts, keys)
    decl = parse_declarations(texts)
    needed = sorted({m for ss in sentences.values() for s in ss for m in s.macros})
    undeclared = [m for m in needed if m not in decl.domains]
    if undeclared:
        raise LicensedError([f"condition macros without a declared domain: {undeclared}"])
    missing = [m for m in needed if values.get(m) is None]
    if missing:
        raise GuardError([GuardProblem("missing", m, "a condition reads it and it has no value") for m in missing])
    probs = [GuardProblem("domain", m, f"value {v!r} outside its declared domain {decl.domains[m]} "
                                       f"({decl.domains[m].key})")
             for m, v in values.items() if m in decl.domains and not decl.domains[m].contains(v)]
    for c in decl.constraints:
        absent = [m for m in c.macros if values.get(m) is None]
        if absent:
            if set(c.macros) & set(needed):
                probs.append(GuardProblem("missing", c.text, f"no value for {absent} ({c.key})"))
            continue
        ok, err = _try(c.text, values)
        if err:
            probs.append(GuardProblem("error", c.text, err))
        elif not ok:
            probs.append(GuardProblem("constraint", c.text, f"violated ({c.key}) by {_show(c.macros, values)}"))
    selected = {}
    for key, ss in sentences.items():
        selected[key] = {}
        for slot, entries in slots_of(ss).items():
            where, held, failed = f"{key} / {slot}", [], False
            for s in entries:
                ok, err = _try(s.condition, values)
                if err:
                    probs.append(GuardProblem("error", where, f"{s.id}: {err}"))
                    failed = True
                elif ok:
                    held.append(s)
            if failed:                                    # a condition that cannot be evaluated decides nothing
                continue
            if len(held) != 1:
                names = sorted({m for s in entries for m in s.macros})
                probs.append(GuardProblem("none true" if not held else "several true", where,
                                          f"{_show(names, values)}; true: {[s.id for s in held]}"))
                continue
            s = held[0]
            for m in s.printed:
                if values.get(m) is None:
                    probs.append(GuardProblem("missing", where, f"{s.id} prints \\{m}, which has no value"))
                elif unprintable(values[m]):
                    probs.append(GuardProblem("printing", where, f"{s.id} prints \\{m} = {values[m]!r}"))
            selected[key][slot] = s
    if probs:
        raise GuardError(probs)
    return selected


# ----------------------------------------------------------------------------- enumeration
SECOND_PASS = "pass with constraint points"


@dataclass
class SlotResult:
    """The enumeration of one slot: its fields count the first pass, and ``second`` is the second pass, with
    constraint points, in the same form (whose own ``second`` is None)."""
    key: str
    slot: str
    ids: tuple[str, ...]                 # the slot's sentences
    macros: tuple[str, ...]              # the macros its conditions read
    assignments: int = 0                 # admissible assignments enumerated
    constraints: int = 0                 # joint constraints applied
    none_true: int = 0
    several_true: int = 0
    example: tuple | None = None         # (first failing assignment, ids of the conditions that held)
    errors: int = 0                      # assignments at which a constraint or a condition cannot be evaluated
    error: tuple | None = None           # (the first of them, its error)
    printing: list = field(default_factory=list)       # (sentence id, macro, value) printed at an unprintable value
    selected: Counter = field(default_factory=Counter)  # sentence id -> assignments that select it
    too_large: int = 0                   # product of the point counts when above MAX_ASSIGNMENTS
    not_enumerated: str = ""             # a construct of the conditions that the enumeration does not cover
    second: SlotResult | None = None     # the second pass, with constraint points (None in that pass itself)

    @property
    def sentences(self) -> int:
        return len(self.ids)

    @property
    def pass_exactly_one(self) -> bool:
        """In this pass, every admissible assignment selects one sentence, and there is one (a pass with no admissible
        point fails: in the pass with constraint points the guard then refuses every outcome, in the first pass the
        constraints may exclude only its points)."""
        return not self.too_large and not self.not_enumerated and self.assignments > 0 and not self.errors \
            and not self.none_true and not self.several_true

    @property
    def pass_ok(self) -> bool:
        """This pass is exactly-one and selects no sentence at a value that it prints and the guard refuses to
        print."""
        return self.pass_exactly_one and not self.printing

    @property
    def exactly_one(self) -> bool:
        """Both passes are exactly-one."""
        return self.pass_exactly_one and (self.second is None or self.second.pass_exactly_one)

    @property
    def ok(self) -> bool:
        """The slot passes: both passes are exactly-one and print no value that the guard refuses to print."""
        return self.pass_ok and (self.second is None or self.second.pass_ok)

    @property
    def never_selected(self) -> list[str]:
        """Sentences that no admissible assignment selects (information): those that neither pass selects, when
        both are enumerated."""
        passes = [self] + ([self.second] if self.second is not None else [])
        if any(p.too_large or p.not_enumerated for p in passes):
            return []
        return [i for i in self.ids if not any(p.selected[i] for p in passes)]


def _operand(node) -> tuple[list, list, list]:
    """The macros, numbers and strings whose value one operand of a comparison takes: ``and``/``or`` give one of
    their operands, a comparison and ``not`` a boolean (which compares as 1 or 0), a tuple its members."""
    if isinstance(node, ast.Name):
        return [node.id[4:]], [], []
    if isinstance(node, (ast.BoolOp, ast.Tuple)):
        ns, cs, ss = [], [], []
        for v in (node.values if isinstance(node, ast.BoolOp) else node.elts):
            a, b, c = _operand(v)
            ns, cs, ss = ns + a, cs + b, ss + c
        return ns, cs, ss
    if isinstance(node, ast.Compare) or (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)):
        return [], [0.0, 1.0], []
    if _literal(node):
        v = ast.literal_eval(node)
        return ([], [], [v]) if isinstance(v, str) else ([], [float(v)], [])
    return [], [], []


def _literals(conds: list[str]):
    """Per macro: the numeric and the string literals of the comparisons that name it (0 for a macro read as a
    truth value), and the other macros that those comparisons name."""
    nums, strs, peers = defaultdict(set), defaultdict(set), defaultdict(set)
    for c in conds:
        for node in ast.walk(ast.parse(_refs_as_names(c), mode="eval")):
            tested = [node.body] if isinstance(node, ast.Expression) else node.values if isinstance(node, ast.BoolOp) \
                else [node.operand] if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not) else []
            for t in tested:                        # its truth value changes at 0
                if isinstance(t, ast.Name):
                    nums[t.id[4:]].add(0.0)
            if not isinstance(node, ast.Compare):
                continue
            ns, cs, ss = [], [], []
            for p in [node.left] + node.comparators:
                a, b, s = _operand(p)
                ns, cs, ss = ns + a, cs + b, ss + s
            for n in ns:
                nums[n].update(cs)
                strs[n].update(ss)
                peers[n].update(x for x in ns if x != n)
    return nums, strs, peers


def _breakpoints(name: str, nums, peers, doms: Mapping[str, Domain]) -> set:
    """The numbers at which a condition of the slot can change truth for the interval macro ``name``: its literals,
    and those of every macro compared with it (a set lends its numbers, a boolean as 1 or 0; an interval its
    literals and finite bounds)."""
    xs = set(nums.get(name, ()))
    for p in peers.get(name, ()):
        pd = doms.get(p)
        if pd is None:
            continue
        if pd.kind == "set":
            xs |= {float(v) for v in pd.values if _is_number(v) or _is_bool(v)}
        else:
            xs |= set(nums.get(p, ())) | {pd.lo, pd.hi}
    return {x for x in xs if math.isfinite(x)}


def _between(a: float, b: float, k: int) -> set:
    """``k`` points strictly between ``a < b``, evenly spaced (the midpoint for one)."""
    if k == 1:
        return {(a + b) / 2}
    return {a + (b - a) * j / (k + 1) for j in range(1, k + 1)}


def _interval_points(dom: Domain, breakpoints: Iterable[float], k: int = 1) -> set:
    """Points of an interval: at the breakpoints inside it, ``k`` between consecutive ones and ``k`` inside each
    open region beyond the outer ones (at its finite bounds and between them when it holds no breakpoint);
    integers for a count (the integers next to every point, and to an integer breakpoint on both sides)."""
    lo, hi = dom.lo, dom.hi
    xs = sorted(x for x in breakpoints if lo <= x <= hi)
    pts = set(xs)
    for a, b in zip(xs, xs[1:]):
        pts |= _between(a, b, k)
    if xs:
        if xs[0] > lo:
            pts |= _between(lo, xs[0], k) if math.isfinite(lo) else {xs[0] - j for j in range(1, k + 1)}
        if xs[-1] < hi:
            pts |= _between(xs[-1], hi, k) if math.isfinite(hi) else {xs[-1] + j for j in range(1, k + 1)}
    else:
        a = lo if math.isfinite(lo) else (hi - 1.0 if math.isfinite(hi) else -1.0)
        b = hi if math.isfinite(hi) else a + 2.0
        pts |= {a, b} | _between(a, b, k)
    if dom.integer:                                 # a non-integer breakpoint lies between its floor and ceiling
        pts = {float(f(p)) for p in pts for f in (math.floor, math.ceil)}
        pts |= {x + dx for x in xs if x.is_integer() for dx in (-1.0, 1.0)}
    return {p for p in pts if lo <= p <= hi}


def _templates(dom: Domain) -> list[str]:
    """The template members of a set (none for an interval)."""
    return [v for v in dom.values if _template(v) is not None]


def _string_points(group: list[str], strs, doms: Mapping[str, Domain]) -> dict[str, list]:
    """Enumeration values of the macros of ``group`` (one wording macro, or several that the slot's comparisons
    connect) whose set has a template member.  The strings of the group are those that the comparisons of any of its
    macros name and the members of their sets; each macro takes its set as declared, a template member replaced by
    as many filled instances as the group has such macros (the same ones for every macro, none of them a string of
    the group), and then every string of the group that its domain holds.  So the macros can tie and differ at
    strings that the slot names nowhere."""
    holders = [g for g in group if _templates(doms[g])]
    named = set().union(*(strs.get(g, ()) for g in group)) \
        | {v for g in group for v in doms[g].values if _template(v) is None}
    avoid = named | {v for g in group for v in doms[g].values}
    inst = {}
    for v in dict.fromkeys(v for g in holders for v in _templates(doms[g])):
        inst[v] = []
        for _ in holders:                           # instances that the slot names nowhere stand for the rest
            inst[v].append(_filled(v, avoid))
            avoid.add(inst[v][-1])
    out = {}
    for g in holders:
        vals = [x for v in doms[g].values for x in inst.get(v, [v])]
        out[g] = vals + sorted(s for s in named if s not in vals and doms[g].contains(s))
    return out


def domain_points(name: str, dom: Domain, nums, strs, peers, doms: Mapping[str, Domain]) -> list:
    """Enumeration values of a declared domain in one slot (``nums``, ``strs``, ``peers``: :func:`_literals`); an
    interval or a wording macro compared with another one takes its points from :func:`slot_points`."""
    if dom.kind == "set":
        if not _templates(dom):
            return list(dom.values)
        return _string_points([name], strs, {name: dom})[name]
    return sorted(_interval_points(dom, _breakpoints(name, nums, peers, doms))) + ([NAN] if dom.nan else [])


def _groups(names: list[str], peers, member) -> list[list[str]]:
    """The groups of two or more of the macros ``names`` that satisfy ``member`` and that the slot's comparisons
    (``peers``) connect, directly or through one another."""
    free = [n for n in names if member(n)]
    seen, groups = set(), []
    for n in free:
        if n in seen:
            continue
        group, todo = [], [n]
        seen.add(n)
        while todo:
            x = todo.pop()
            group.append(x)
            for p in sorted(peers.get(x, ())):
                if p in free and p not in seen:
                    seen.add(p)
                    todo.append(p)
        if len(group) > 1:
            groups.append(sorted(group))
    return groups


def applied_constraints(entries: list[Sentence], decl: Declarations) -> list[Constraint]:
    """The joint constraints that apply to one slot: those whose macros its conditions all read."""
    names = {m for s in entries for m in s.macros}
    return [c for c in decl.constraints if set(c.macros) <= names]


def slot_points(entries: list[Sentence], decl: Declarations, constraint_points: bool = False) -> dict[str, list]:
    """``{macro: enumeration values}`` of the macros that one slot's conditions read, in name order, from the
    comparisons of its conditions (the first pass) or, with ``constraint_points`` (the second pass), from those of
    its conditions and of the joint constraints that apply to it (:func:`applied_constraints`).  The intervals that
    these comparisons connect (:func:`_groups`) share the breakpoints of all of them, take as many points in every
    gap as the group has members (a real member also in every gap that the integers of a count member split), and
    then every point of the group that lies in their own domain, so that each order of the members and each tie is
    enumerated; the wording macros that they connect take their points from :func:`_string_points`.  Raises
    :class:`NotEnumerated` when wording macros with a template member are compared with each other (directly or
    through others with one) and share no template member."""
    names = sorted({m for s in entries for m in s.macros})
    doms = decl.domains
    missing = [n for n in names if n not in doms]
    if missing:
        raise LicensedError([f"{entries[0].key} / {entries[0].slot}: condition macros without a declared domain "
                             f"{missing}"])
    exprs = [s.condition for s in entries]
    if constraint_points:
        exprs += [c.text for c in applied_constraints(entries, decl)]
    nums, strs, peers = _literals(exprs)
    out = {n: domain_points(n, doms[n], nums, strs, peers, doms) for n in names}
    for group in _groups(names, peers, lambda n: doms[n].kind == "interval" and doms[n].lo < doms[n].hi):
        xs = set().union(*(_breakpoints(g, nums, peers, doms) for g in group))
        ints = set().union(*(_interval_points(doms[g], xs, len(group)) for g in group if doms[g].integer))
        # the integers of a count split the gaps of the real members, which then lie on both sides of each of them
        shared = ints.union(*(_interval_points(doms[g], xs | ints, len(group)) for g in group if not doms[g].integer))
        for g in group:
            d = doms[g]
            out[g] = sorted(p for p in shared if d.lo <= p <= d.hi and (not d.integer or p.is_integer())) \
                + ([NAN] if d.nan else [])
    wording = {n for n in names if doms[n].kind == "set" and all(isinstance(v, str) for v in doms[n].values)}
    for group in _groups(names, peers, lambda n: n in wording):
        holders = [g for g in group if _templates(doms[g])]
        for tied in _groups(holders, peers, lambda n: True):      # those that can tie at a string named nowhere
            if not set.intersection(*(set(_templates(doms[g])) for g in tied)):
                raise NotEnumerated(", ".join(f"{{{g}}}" for g in tied) + ": compared with each other, they share no "
                                    "template member (whether their instances can tie is not decided)")
        out.update(_string_points(group, strs, doms))
    return out


def enumerate_slot(entries: list[Sentence], decl: Declarations, max_assignments: int = MAX_ASSIGNMENTS) -> SlotResult:
    """Exactly-one of one slot's conditions on the admissible assignments of their macros' declared domains: the
    first pass, with the second pass (with constraint points) as its ``second``."""
    res = _enumerate_pass(entries, decl, max_assignments, constraint_points=False)
    res.second = _enumerate_pass(entries, decl, max_assignments, constraint_points=True)
    return res


def _enumerate_pass(entries: list[Sentence], decl: Declarations, max_assignments: int,
                    constraint_points: bool) -> SlotResult:
    """One pass of :func:`enumerate_slot` on the points of :func:`slot_points`."""
    names = sorted({m for s in entries for m in s.macros})
    res = SlotResult(entries[0].key, entries[0].slot, tuple(s.id for s in entries), tuple(names))
    try:
        by_name = slot_points(entries, decl, constraint_points)
    except NotEnumerated as e:
        res.not_enumerated = str(e)
        return res
    pts = [by_name[n] for n in names]
    size = math.prod(len(p) for p in pts)
    if size > max_assignments:
        res.too_large = size
        return res
    fns = [_compile(s.condition, names) for s in entries]
    applied = applied_constraints(entries, decl)
    res.constraints = len(applied)
    cfs = [_compile(c.text, names) for c in applied]
    printed = [[(m, names.index(m)) for m in s.printed if m in names] for s in entries]
    seen = set()
    evpts = [[PN._val(v) for v in p] for p in pts]             # the values as prose_numbers._eval sees them

    def failed(raw: tuple, what: str, e: Exception) -> None:   # as in the guard, an error decides nothing
        res.errors += 1
        if res.error is None:
            res.error = (dict(zip(names, raw)), f"{what}: {type(e).__name__}: {e}")

    def admissible(raw: tuple, ev: tuple) -> bool:
        for c, f in zip(applied, cfs):
            try:
                if not f(*ev):
                    return False
            except Exception as e:  # noqa: BLE001 - reported per slot
                failed(raw, f"joint constraint {c.text!r}", e)
                return False
        return True

    for raw, ev in zip(itertools.product(*pts), itertools.product(*evpts)):
        if not admissible(raw, ev):
            continue
        res.assignments += 1
        hits, err = [], None
        for i, f in enumerate(fns):
            try:
                if f(*ev):
                    hits.append(i)
            except Exception as e:  # noqa: BLE001 - reported per slot
                err = err or (entries[i].id, e)
        if err:
            failed(raw, *err)
            continue
        if len(hits) != 1:
            if hits:
                res.several_true += 1
            else:
                res.none_true += 1
            if res.example is None:
                res.example = (dict(zip(names, raw)), [entries[i].id for i in hits])
            continue
        sel = entries[hits[0]].id
        res.selected[sel] += 1
        for m, i in printed[hits[0]]:
            if unprintable(raw[i]) and (sel, m) not in seen:
                seen.add((sel, m))
                res.printing.append((sel, m, raw[i]))
    return res


def enumerate_slots(texts: Mapping, keys: Iterable[str] | None = None,
                    max_assignments: int = MAX_ASSIGNMENTS) -> list[SlotResult]:
    """:func:`enumerate_slot` for every slot of the licensed-sentence ``keys`` (default: all four)."""
    return check(texts, keys, max_assignments).results


@dataclass
class Summary:
    component: str
    key: str
    sentences: int
    slots: int
    assignments: int                     # admissible assignments of the first pass
    failing: list[SlotResult]            # slots whose first pass fails
    second_assignments: int              # admissible assignments of the second pass, with constraint points
    second_failing: list[SlotResult]     # slots whose second pass fails


@dataclass
class Report:
    declarations: Declarations
    summaries: list[Summary]
    results: list[SlotResult]

    @property
    def ok(self) -> bool:
        """Every slot passes both passes."""
        return all(r.ok for r in self.results)


def check(texts: Mapping, keys: Iterable[str] | None = None, max_assignments: int = MAX_ASSIGNMENTS) -> Report:
    """The exactly-one enumeration of every slot of the licensed-sentence ``keys`` (default: all four), both
    passes, with a summary per component; raises :class:`LicensedError` listing every slot whose conditions read a
    macro without a declared domain."""
    sentences = parse_sentences(texts, keys)
    decl = parse_declarations(texts)
    undeclared = [f"{key} / {slot}: condition macros without a declared domain {miss}"
                  for key, ss in sentences.items() for slot, entries in slots_of(ss).items()
                  for miss in [sorted({m for s in entries for m in s.macros} - set(decl.domains))] if miss]
    if undeclared:
        raise LicensedError(undeclared)
    comp = {v: k for k, v in LS_KEYS.items()}
    summaries, results = [], []
    for key, ss in sentences.items():
        rs = [enumerate_slot(entries, decl, max_assignments) for entries in slots_of(ss).values()]
        summaries.append(Summary(comp.get(key, key), key, len(ss), len(rs), sum(r.assignments for r in rs),
                                 [r for r in rs if not r.pass_ok], sum(r.second.assignments for r in rs),
                                 [r for r in rs if not r.second.pass_ok]))
        results += rs
    return Report(decl, summaries, results)


# ----------------------------------------------------------------------------- CLI
def _describe(r: SlotResult) -> str:
    """Why one pass of a slot fails.  A pass with no admissible point is described as a slot with no admissible
    assignment only when it is the pass with constraint points, or when that pass (its ``second``) is enumerated,
    evaluates every point and admits none; otherwise its line says what the pass with constraint points finds."""
    what = []
    if r.too_large:
        what.append(f"not enumerated ({r.too_large:,} assignments)")
    elif r.not_enumerated:
        what.append(f"not enumerated ({r.not_enumerated})")
    elif not r.assignments and not r.errors:
        s = r.second
        if s is None or not (s.assignments or s.errors or s.too_large or s.not_enumerated):
            what.append("no admissible assignment")
        elif s.assignments:
            what.append(f"no point of this pass is admissible ({s.assignments:,} admissible assignments with "
                        "constraint points)")
        elif s.errors:                              # with no admissible point, every error is a constraint's
            what.append(f"no point of this pass is admissible (a joint constraint cannot be evaluated in "
                        f"{s.errors:,} assignments with constraint points)")
        else:
            what.append("no point of this pass is admissible (the pass with constraint points is not enumerated)")
    if r.errors:
        what.append(f"cannot be evaluated in {r.errors:,}, e.g. {r.error[0]}: {r.error[1]}")
    if r.none_true:
        what.append(f"no true condition in {r.none_true:,}")
    if r.several_true:
        what.append(f"several true conditions in {r.several_true:,}")
    if r.example:
        what.append(f"e.g. {r.example[0]} -> {r.example[1]}")
    if r.printing:
        what.append(f"prints NaN, an infinite number, a boolean or 'none': {r.printing[:4]}")
    return f"{r.key} / {r.slot}: " + "; ".join(what)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sagmb.paper_assets.licensed", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="exactly-one enumeration of every slot (both passes), with counts per component")
    c.add_argument("--key-dir", type=Path, default=None,
                   help="directory of drafted key files keys_*.json (default: the keys of PRESPECIFIED)")
    c.add_argument("--slots", action="store_true", help="print one line per slot")
    a = ap.parse_args(argv)
    try:
        rep = check(key_dir_texts(a.key_dir) if a.key_dir else prespecified_texts())
    except LicensedError as e:
        print(f"[licensed] {e}")
        return 1
    decl = rep.declarations
    print(f"[licensed] {len(decl.domains)} declared condition macros and {len(decl.constraints)} joint constraints "
          f"in {len({d.key for d in decl.domains.values()} | {x.key for x in decl.constraints})} keys")
    if a.slots:
        for r in rep.results:
            print(f"    {r.key} / {r.slot}: {r.sentences} sentences, {len(r.macros)} macros, {r.assignments:,} "
                  f"admissible assignments ({r.second.assignments:,} with constraint points), {r.constraints} "
                  f"constraints applied, {'exactly-one' if r.ok else 'FAILS'}")
    for s in rep.summaries:
        print(f"[licensed] {s.component} {s.key}: {s.sentences} sentences in {s.slots} slots, {s.assignments:,} "
              f"admissible assignments, slots that fail: {len(s.failing)}")
        for r in s.failing:
            print("    ", _describe(r))
        print(f"[licensed] {s.component} {s.key}, {SECOND_PASS}: {s.second_assignments:,} admissible assignments, "
              f"slots that fail: {len(s.second_failing)}")
        for r in s.second_failing:
            print("    ", _describe(r.second))
        never = [i for r in rep.results if r.key == s.key for i in r.never_selected]
        if never:
            print(f"     information: sentences that no admissible assignment selects: {never}")
    n_fail, n_fail2 = sum(len(s.failing) for s in rep.summaries), sum(len(s.second_failing) for s in rep.summaries)
    print(f"[licensed] {sum(s.sentences for s in rep.summaries)} sentences in "
          f"{sum(s.slots for s in rep.summaries)} slots, {sum(s.assignments for s in rep.summaries):,} admissible "
          f"assignments; " + ("every slot exactly-one" if not n_fail else f"{n_fail} slots fail"))
    print(f"[licensed] {SECOND_PASS}: {sum(s.second_assignments for s in rep.summaries):,} admissible assignments; "
          + ("every slot exactly-one" if not n_fail2 else f"{n_fail2} slots fail"))
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
