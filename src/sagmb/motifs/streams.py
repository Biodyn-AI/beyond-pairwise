"""Stream labels of the C3 methods (``motifs.streams``, ``sim.motifs_streams``).

Every random draw of a C3 method comes from ``common.rng(label)`` or, in a compiled kernel, from one seed
``common.seed_for(label)`` per graph or replicate.  ``motifs.streams`` writes an application label as
``motifs.<family>.<dataset>.<rest>`` and ``sim.motifs_streams`` writes the label of the same draw in a simulation as
``<dataset label>.<family>.<rest>``, the dataset label being that of a replicate, timing-only or truth dataset
without its part.  :class:`Streams` writes both forms from one set of methods, so that the estimator code never
builds a label by hand.

Index widths (``motifs.streams``): ``rep<bbbb>``, ``g<iiii>`` (mixing graphs ``g<ii>``), ``fold<dd>``, ``deg<jj>``,
pilots ``<jj>`` or ``<j>``, ``k<kk>`` the number of factors, ``kap<kkk>`` = 10 x kappa.  The N4 datasets of a truth
dataset use ``rep<bbb>`` (``sim.motifs_streams``): pass ``width=3``.
"""
from __future__ import annotations

from dataclasses import dataclass

SCORES = ("s1", "s2", "fadj", "lw")     # 'lw': the Ledoit-Wolf partial-correlation score of the simulation
NULLS = ("n1", "n1b", "n3", "n3b")
N4R_PARTS = ("graph", "weights", "latent")


def kap(kappa: float) -> str:
    """``kap<kkk>``: 10 x kappa in 3 digits (025, 050, 100, 200, 400)."""
    v = round(10 * float(kappa))
    if abs(v - 10 * float(kappa)) > 1e-9 or not 0 < v < 1000:
        raise ValueError(f"kappa {kappa!r} has no 3-digit token")
    return f"kap{v:03d}"


def _pad(i: int, width: int) -> str:
    i = int(i)
    if i < 0 or len(str(i)) > width:
        raise ValueError(f"index {i} does not fit {width} digits")
    return f"{i:0{width}d}"


@dataclass(frozen=True)
class Streams:
    """Labels of the method draws of one dataset.

    ``dataset`` is the simulation label of the dataset (``sim.motifs.A.A1.rep007``) or, with ``app=True``, the
    application dataset token (``immune``).
    """
    dataset: str
    app: bool = False

    def _label(self, family: str, *rest: str) -> str:
        tail = ".".join(rest)
        if self.app:
            return f"motifs.{family}.{self.dataset}" + (f".{tail}" if tail else "")
        return f"{self.dataset}.{family}" + (f".{tail}" if tail else "")

    def tie_key(self) -> str:
        return self._label("tie_key")

    def graph_null(self, score: str, kappa: float, null: str, g: int, fold: int | None = None) -> str:
        """A graph-null graph; with ``fold`` the graph of a jackknife fold (its own stream)."""
        _check(score, SCORES), _check(null, NULLS)
        rest = [score, kap(kappa), null]
        if fold is not None:
            rest.append("fold" + _pad(fold, 2))
        return self._label("graph_null", *rest, "g" + _pad(g, 4))

    def graph_null_mix(self, score: str, null: str, g: int) -> str:
        """An extra graph of the mixing rule (g = 0-49 at 300|E| attempts, 50-99 at 1,000|E|)."""
        _check(score, SCORES), _check(null, NULLS)
        return self._label("graph_null_mix", score, null, "g" + _pad(g, 2))

    def n4(self, k: int, b: int, width: int = 4) -> str:
        """The draw (F_b, E_b) of N4 replicate ``b`` at ``k`` factors, shared by N4^W and by every fold."""
        return self._label("n4", "k" + _pad(k, 2), "rep" + _pad(b, width))

    def n4cal(self, k: int, b: int, j: int, kappa: float, width: int = 4) -> str:
        """Inner N3b graph ``j`` of N4 replicate ``b`` (identical in every fold)."""
        return self._label("n4cal", "k" + _pad(k, 2), "rep" + _pad(b, width), "deg" + _pad(j, 2), kap(kappa))

    def pit_pilot(self, k: int, j: int) -> str:
        return self._label("pit_pilot", "k" + _pad(k, 2), _pad(j, 2))

    def n4r_order(self) -> str:
        return self._label("n4r_order")

    def n4r(self, b: int, part: str) -> str:
        _check(part, N4R_PARTS)
        return self._label("n4r", "rep" + _pad(b, 4), part)

    def n4r_pilot(self, j: int) -> str:
        return self._label("n4r_pilot", _pad(j, 1))

    # simulation-only suffixes (sim.motifs_streams)
    def n4rnott(self, b: int, part: str) -> str:
        _check(part, N4R_PARTS)
        return self._label("n4rnott", "rep" + _pad(b, 4), part)

    def n5(self, b: int) -> str:
        return self._label("n5", "rep" + _pad(b, 4))

    def closure_groups(self) -> str:
        return self._label("closure_groups")

    def n3b_inner(self, j: int, kappa: float) -> str:
        """Inner N3b graph ``j`` of a generator truth dataset (``<dataset>.n3b.deg<jj>.kap<kkk>``)."""
        return self._label("n3b", "deg" + _pad(j, 2), kap(kappa))


def _check(token: str, allowed: tuple[str, ...]) -> None:
    if token not in allowed:
        raise ValueError(f"{token!r} is not one of {allowed}")
