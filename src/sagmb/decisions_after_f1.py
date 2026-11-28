"""Decision-log rows written after the F1 freeze (module ``after_f1``).

Three kinds of rows, told apart by the prefix of their id:

* ``proc_``: how the work after F1 is done (decided by the author);
* ``dev_``: a departure from an F1 text.  No PRESPECIFIED text is edited after F1 and no superseding freeze is
  written; the departure is recorded here with its reason and date, and the supplement lists these rows;
* ``int_``: the meaning the code gives to an F1 text that allows more than one, where the choice can change a
  simulated number, a table or a claim.

Every row carries its own date.  A row says whether it was written before or after the output it concerns existed.
The ``int_`` and ``dev_`` rows of a component are held in a file of their own (``decisions_after_f1_c1.py`` for C1,
``decisions_after_f1_c2.py`` for C2, ``decisions_after_f1_c3.py`` for C3, ``decisions_after_f1_c4.py`` for C4) and
written with this module.

    python -m sagmb.decisions write after_f1
"""
from __future__ import annotations

DATE_ROUTE = "2026-11-22"

PROCEDURE = [
    ("proc_after_f1", DATE_ROUTE, "author_decision",
     "Procedure for the work after the F1 freeze: (1) the scientific content of the F1 keys is implemented as "
     "written: the designs, methods, estimators, replicate counts, switching rules and analyses; (2) the F1 texts "
     "that prescribe how the process is enforced by code are not implemented: guard code completed before any "
     "simulation, blind input readers and output checks, content hashes carried from stage to stage, timing "
     "probes with budget and cap gates and their decision rows; the guards that existed at F1 stay in force and "
     "none is added; (3) no PRESPECIFIED text is edited and no superseding freeze is written: every departure "
     "from an F1 text is a dated row of this module whose id begins dev_, and the supplement lists these rows; "
     "(4) where an F1 text allows more than one meaning or is silent, the implementer chooses; a choice that can "
     "change a simulated number, a table or a claim is a dated row of this module whose id begins int_, and a "
     "choice that changes a planned analysis, drops one or changes a claim is put to the author first; (5) the "
     "order of work is unchanged: simulations first, then the switching rules fix the application settings, and "
     "no statistic of two genes is computed on the application data before the settings are fixed; (6) the "
     "components are built and simulated one at a time, in the order C1, C3, C2, C4, and after the simulation "
     "tables of each the author decides whether the next is added; the application analyses start when the "
     "simulations of every kept component are complete; a planned component that is not built is a dev_ row with "
     "its reason; (7) each estimator is tested against a closed form, a brute-force computation or an "
     "independent implementation, and the code of each component is reviewed once by an independent reader",
     "author 2026-11-22, on a sizing of the remaining work; decided before any simulation or timing run and "
     "before any statistic of two genes on the application data; the manuscript states what was fixed in advance "
     "at F1 and that enforcement by code stopped there"),
]

# Departures from an F1 text that the author decided (each before the output it concerns existed)
AUTHOR_DEVIATIONS = [
    ("dev_s5_truth_units", DATE_ROUTE, "author_decision",
     "S5 plasmode of the C1 simulation (sim.cond_s5): the true state means and contrasts of a profile are computed "
     "per label block and combined as the analysis combines them: for each truth donor and eligible state, one "
     "large unit per label block of a real donor of that state, with cell libraries drawn from that block's real "
     "cells, the block values combined with the weights of cond.unit_statistic and cond.donor_state_value. The key "
     "states one 10,000-cell unit per donor and state with libraries drawn from the state's pooled real cells. "
     "Reason: the method analyses within label blocks, and on scale O the statistic depends on the spread of the "
     "libraries within the sample, so the value of a pooled unit is not the expectation of the contrast that the "
     "interval targets; where the blocks of a state differ in depth, the non-coverage of the true contrast would "
     "contain this gap. The truths of the key's definition are computed and stored as well, and the pooled "
     "non-coverage under them is reported beside the primary one. The primary reading feeds clause (ii) of "
     "cond.fdr_claim_rule and the veto of its point_null member",
     "author 2026-11-22; raised by the independent review of the C1 code, on simulated counts drawn on real "
     "profile designs (design quantities only): a gap of about half a CR2 standard error on a profile with plasma "
     "cells; decided before any S5 replicate ran and before any statistic of two genes on the application data"),
    ("dev_memento_size_factors", DATE_ROUTE, "author_decision",
     "memento in the C1 simulations (cond.memento, sim.cond_methods; row memento_install): each cell's size factor "
     "is computed by the package's formula from all three count columns of a simulated dataset (gene a, gene b and "
     "the rest of the library) and not from the package's own choice of least variable genes, which on three "
     "columns selects the tested genes themselves; every other setting is that of row memento_install; each "
     "memento row of a simulation records the size factor used. The application placebos, where the full gene "
     "matrix exists, are not changed by this row",
     "author 2026-11-22; on six trial datasets with the package's own choice three calls failed, one dropped a "
     "gene and two ran on a size factor taken from the tested genes; decided before any simulation replicate ran; "
     "memento rows enter no switching rule"),
]


def rows() -> list[dict]:
    """The rows of the module: the procedure, the author's deviations, then the rows of each component
    (C1: ``decisions_after_f1_c1``; C2: ``decisions_after_f1_c2``; C4: ``decisions_after_f1_c4``; C3:
    ``decisions_after_f1_c3``), in this order.  It is not the order of the dates (C3 was built before C2, C4 after
    both): the rows of C3 keep the last place, where they were first written; each row carries its own date."""
    from . import decisions_after_f1_c1 as c1
    from . import decisions_after_f1_c2 as c2
    from . import decisions_after_f1_c3 as c3
    from . import decisions_after_f1_c4 as c4
    out = [dict(id=i, date=d, status=s, item=it, note=n) for i, d, s, it, n in PROCEDURE + AUTHOR_DEVIATIONS]
    return out + c1.rows() + c2.rows() + c4.rows() + c3.rows()
