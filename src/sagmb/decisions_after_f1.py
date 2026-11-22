"""Decision-log rows written after the F1 freeze (module ``after_f1``).

Three kinds of rows, told apart by the prefix of their id:

* ``proc_``: how the work after F1 is done (decided by the author);
* ``dev_``: a departure from an F1 text.  No PRESPECIFIED text is edited after F1 and no superseding freeze is
  written; the departure is recorded here with its reason and date, and the supplement lists these rows;
* ``int_``: the meaning the code gives to an F1 text that allows more than one, where the choice can change a
  simulated number, a table or a claim.

Every row carries its own date.  A row says whether it was written before or after the output it concerns existed.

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


def rows() -> list[dict]:
    return [dict(id=i, date=d, status=s, item=it, note=n) for i, d, s, it, n in PROCEDURE]
