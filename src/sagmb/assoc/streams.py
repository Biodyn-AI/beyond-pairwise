"""Stream labels of the application draws of C4 (``assoc.splits``, ``assoc.bootstrap``, ``shared.streams``).

Every random draw on application data comes from ``common.rng(label)``; a label names one draw family and is
never reused for another.  This module writes the labels that the C4 keys name, from their parts and with the
pieces of ``sagmb.sim.labels`` (the label grammar of ``shared.streams``:
``<component>.<purpose>[.<dataset or lineage>][.<unit>][.<index>]``, indices zero-padded to a fixed width).  The
functions are pure string functions: no generator is created here and nothing is read.

Keys followed:

* ``assoc.splits``: :func:`split`, the donor order of split r (``assoc.split.r<rr>``, r = 00..49), and
  :func:`boot_split`, the donor order of split s = 1, 2 of bootstrap replicate b (``assoc.boot.b<bbb>.split<s>``);
* ``assoc.bootstrap``: :func:`boot_donors` (``assoc.boot.b<bbb>.donors``, b = 000..499), :func:`boot_pigeon`
  (``assoc.boot.b<bbb>.pigeon``, and ``assoc.boot.b<bbb>.pigeon.<ref>`` for the reference sensitivities,
  b = 000..199, ``<ref>`` = ``dorothea_ab`` or ``trrust_v2``) and :func:`app_timing`
  (``assoc.app_timing.b<b>``, b = 0..4, not padded, never a replicate stream);
* ``assoc.score_l``: :func:`half_root`, the root of the pseudotime of half h of split r in a lineage
  (``assoc.half_root.<lineage>.r<rr>.h<h>``), and :func:`half_root_boot`, its bootstrap form
  (``assoc.half_root.<lineage>.b<bbb>.s<s>.h<h>``);
* ``assoc.controls``: :func:`controls`, reference set i = 1, 2, 3 (``assoc.controls.<i>``).

The labels of the simulation (``sim.assoc.<cell>.rep<iiii>`` and what follows it) are written by
``sagmb.sim.assoc.design``.
"""
from __future__ import annotations

from numbers import Integral

from sagmb.sim import labels

COMPONENT = "assoc"
N_SPLITS = 50                               # donor-half splits r = 00..49 (assoc.splits)
N_BOOT = 500                                # bootstrap replicates b = 000..499 (assoc.bootstrap)
N_BOOT_REFERENCE = 200                      # the reference sensitivities use b = 000..199
N_TIMING = 5                                # timing-only bootstrap replicates b = 0..4
N_CONTROL_SETS = 3                          # reference sets R4_1, R4_2, R4_3 (assoc.controls)
WIDTH_SPLIT = 2                             # r<rr>
WIDTH_BOOT = 3                              # b<bbb>
LINEAGES = ("B_plasma", "mono_macro")       # the primary lineages (assoc.e4)
REFERENCES = ("dorothea_ab", "trrust_v2")   # <ref> of the reference pigeonhole streams
HALVES = (1, 2)                             # h<h>, and the splits s<s> of a bootstrap replicate


def _index(i, n: int, what: str) -> int:
    """``i`` as an int in 0..n-1."""
    if isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < n:
        raise ValueError(f"{what} is an integer from 0 to {n - 1}, not {i!r}")
    return int(i)


def _one_or_two(i, what: str) -> int:
    if isinstance(i, bool) or not isinstance(i, Integral) or i not in HALVES:
        raise ValueError(f"{what} is 1 or 2, not {i!r}")
    return int(i)


def _lineage(lineage: str) -> str:
    if lineage not in LINEAGES:
        raise ValueError(f"a lineage of C4 is one of {LINEAGES}, not {lineage!r}")
    return lineage


def split(r: int) -> str:
    """The donor order of split ``r``: ``assoc.split.r<rr>``."""
    return labels.sub(COMPONENT, "split", labels.indexed("r", _index(r, N_SPLITS, "a split index"), WIDTH_SPLIT))


def splits() -> tuple[str, ...]:
    """The labels of the 50 splits, r = 00..49."""
    return tuple(split(r) for r in range(N_SPLITS))


def boot(b: int) -> str:
    """The base of the labels of bootstrap replicate ``b``: ``assoc.boot.b<bbb>`` (no draw has this label)."""
    return labels.sub(COMPONENT, "boot", labels.indexed("b", _index(b, N_BOOT, "a bootstrap index"), WIDTH_BOOT))


def boot_donors(b: int) -> str:
    """The donor draw of bootstrap replicate ``b``: ``assoc.boot.b<bbb>.donors``."""
    return labels.sub(boot(b), "donors")


def boot_split(b: int, s: int) -> str:
    """The donor order of split ``s`` (1 or 2) of bootstrap replicate ``b``: ``assoc.boot.b<bbb>.split<s>``."""
    return labels.sub(boot(b), labels.indexed("split", _one_or_two(s, "a split of a bootstrap replicate"), 1))


def boot_pigeon(b: int, ref: str | None = None) -> str:
    """The pigeonhole weights of bootstrap replicate ``b``: ``assoc.boot.b<bbb>.pigeon`` over the TFs and targets
    of E4, and ``assoc.boot.b<bbb>.pigeon.<ref>`` over those of the E4 of a reference sensitivity (``ref`` one of
    :data:`REFERENCES`; b = 000..199)."""
    if ref is None:
        return labels.sub(boot(b), "pigeon")
    if ref not in REFERENCES:
        raise ValueError(f"a reference sensitivity is one of {REFERENCES}, not {ref!r}")
    _index(b, N_BOOT_REFERENCE, "a bootstrap index of a reference sensitivity")
    return labels.sub(boot(b), "pigeon", ref)


def half_root(lineage: str, r: int, h: int) -> str:
    """The root draw of the pseudotime of half ``h`` (1 or 2) of split ``r`` in a lineage:
    ``assoc.half_root.<lineage>.r<rr>.h<h>``."""
    return labels.sub(COMPONENT, "half_root", _lineage(lineage),
                      labels.indexed("r", _index(r, N_SPLITS, "a split index"), WIDTH_SPLIT),
                      labels.indexed("h", _one_or_two(h, "a half"), 1))


def half_root_boot(lineage: str, b: int, s: int, h: int) -> str:
    """The root draw of half ``h`` of split ``s`` of bootstrap replicate ``b`` in a lineage:
    ``assoc.half_root.<lineage>.b<bbb>.s<s>.h<h>``."""
    return labels.sub(COMPONENT, "half_root", _lineage(lineage),
                      labels.indexed("b", _index(b, N_BOOT, "a bootstrap index"), WIDTH_BOOT),
                      labels.indexed("s", _one_or_two(s, "a split of a bootstrap replicate"), 1),
                      labels.indexed("h", _one_or_two(h, "a half"), 1))


def controls(i: int) -> str:
    """The draw of reference set ``i`` (1, 2 or 3): ``assoc.controls.<i>``."""
    if isinstance(i, bool) or not isinstance(i, Integral) or not 1 <= i <= N_CONTROL_SETS:
        raise ValueError(f"a reference set is 1 to {N_CONTROL_SETS}, not {i!r}")
    return labels.sub(COMPONENT, "controls", str(int(i)))


def app_timing(b: int) -> str:
    """Timing-only bootstrap replicate ``b`` (0 to 4) of the application: ``assoc.app_timing.b<b>``, not padded
    and never a replicate stream."""
    return labels.sub(COMPONENT, "app_timing", labels.indexed("b", _index(b, N_TIMING, "a timing index"), 1))
