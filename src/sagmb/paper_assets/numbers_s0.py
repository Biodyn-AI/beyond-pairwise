"""Macros of stage S0: prespecified shared constants and counts from the decision log.

They exercise the number machinery before any analysis table exists (``PRESPECIFIED['shared']`` and
``data/sagmb/tables/analysis_decisions.csv``, module ``s0`` only, so that rows of later modules do not change
them; the exception is ``nSharedKeys``, which counts the current ``pre.shared`` rows of every module: s0, s1 and
the gate-G1 module g1 each hold some, and a replaced row is ``superseded``, so the count equals the number of
shared keys).  No sentence uses them yet, so every one is flagged ``helper`` (exempt from the unused-macro rule);
drop the flag when a sentence uses the macro, and remove the macros that stay unused before submission.
Later stages add their own ``numbers_<part>.py`` and list it in ``prose_numbers_spec.PARTS``.

    cd repo && PYTHONPATH=src python -m sagmb.make_paper_assets numbers
"""
from __future__ import annotations

from .prose_numbers_spec import C, E, N, Num

SH = "PRESPECIFIED:shared"
LOG = "analysis_decisions.csv"
S0 = "module == 's0'"


def specs() -> list[Num]:
    out = [
        # ------------------------------------------------------------ design constants
        C("nSeed", f"{SH}.seed", "plain", note="base seed of every random stream (common.seed_for)"),
        C("nBlockMinCells", f"{SH}.block_min_cells", "int", note="minimum cells per donor x tissue x cell-type block"),
        C("nBlockCap", f"{SH}.block_cap", "int", note="cells per block are capped at this number"),
        C("nBlockCapSens", f"{SH}.block_cap_sensitivity", "int", note="cap of the sensitivity analysis",
          require="{nBlockCapSens} > {nBlockCap}", require_note="'a larger cap' in the sensitivity sentence"),
        C("nAlpha", f"{SH}.alpha", "r2", note="nominal level of every test"),
        C("nMarginCond", f"{SH}.margins.cond_m_fisher_z", "r1", note="C1 margin m (Fisher-z scale)"),
        C("nMarginMotifRatio", f"{SH}.margins.motifs_delta_log_ratio", "r2", regex=r"log\(([0-9.]+)\)",
          note="C3 margin delta = log of this ratio", require="{nMarginMotifRatio} > 1",
          require_note="the margin is a ratio above one"),
        C("nMarginAssoc", f"{SH}.margins.assoc_Delta_rho", "r1", note="C4 margin Delta (latent correlation)",
          require="0 < {nMarginAssoc} < 1", require_note="a correlation margin"),
        C("nBradleyLo", f"{SH}.bradley_rule", "r3", regex=r"lies in \[\s*([0-9.]+)\s*,",
          note="lower end of the Bradley calibration band", require="abs({nBradleyLo} - {nAlpha} / 2) < 1e-12",
          require_note="Bradley's liberal criterion: alpha/2"),
        C("nBradleyHi", f"{SH}.bradley_rule", "r3", regex=r"lies in \[\s*[0-9.]+\s*,\s*([0-9.]+)\s*\]",
          note="upper end of the Bradley calibration band", require="abs({nBradleyHi} - 1.5 * {nAlpha}) < 1e-12",
          require_note="Bradley's liberal criterion: 3 alpha/2"),
        C("nMaxHeavy", f"{SH}.max_heavy_processes", "word", note="heavy stages run on at most this many processes"),
        C("nThreads", f"{SH}.threads_per_process", "word", note="BLAS/OpenMP threads per process"),
        C("nNestedLevels", f"{SH}.nested_levels", "word", agg="len",
          note="levels of the nesting cell < 10X run < tissue < donor"),
        # ------------------------------------------------------------ decision log (module s0)
        N("nDecRowsSzero", LOG, S0, "id", "int", agg="count", note="rows of the decision log written at S0"),
        # the four groups are told apart by id prefix, so that they stay disjoint whatever status a retirement has
        N("nDecAuthorSzero", LOG, f"{S0} and status == 'author_decision' and id.str.startswith('g0_')", "id", "word",
          agg="count", note="author decisions at gate G0"),
        N("nDecRetiredSzero", LOG, f"{S0} and id.str.startswith('ret_')", "id", "word", agg="count",
          note="legacy claims retired at S0 (author decisions too)"),
        N("nDecLooksSzero", LOG, f"{S0} and status == 'pre_freeze_look'", "id", "word", agg="count",
          note="disclosed looks at application data before the freeze"),
        # current shared keys: one prespecified pre.shared row each, whichever stage logged it
        N("nSharedKeys", LOG, "status == 'prespecified' and id.str.startswith('pre.shared.')", "id",
          "int", agg="count", note="prespecified shared keys with a decision-log row (all modules)",
          require="{nSharedKeys} == {nSharedKeysSpec}", require_note="'every shared key has a dated row'"),
        C("nSharedKeysSpec", SH, "int", agg="len", helper=True, note="top-level keys of PRESPECIFIED['shared']"),
        N("nSharedRowsSzero", LOG, f"{S0} and id.str.startswith('pre.shared.')", "id", "int", agg="count",
          helper=True, note="pre.shared rows written at S0 (prespecified or later superseded)"),
        E("nDecOtherSzero", "{nDecRowsSzero} - {nDecAuthorSzero} - {nDecRetiredSzero} - {nDecLooksSzero} - "
          "{nSharedRowsSzero}", "int", helper=True, note="S0 rows outside the four groups",
          require="{nDecOtherSzero} == 0", require_note="the S0 rows are exactly these four groups"),
    ]
    for n in out:            # reserved for sentences not yet written (see the module docstring)
        n.helper = True
    return out
