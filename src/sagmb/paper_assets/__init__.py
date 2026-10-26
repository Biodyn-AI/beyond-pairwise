"""Manuscript assets of the SAGMB paper: number macros, tables, figures and the manuscript checker.

Every printed number is read from ``data/sagmb/tables/*.csv`` or ``common.PRESPECIFIED`` by these modules;
nothing is typed by hand (adapted from subproject 24 ``src/r2/paper_assets``).

* ``style``              paths, A4 geometry, fonts, the greyscale-safe Okabe-Ito series, provenance, ``save_figure``;
* ``textable``           CSV -> booktabs LaTeX tables with registered cells, footnotes, compile check;
* ``tables``/``figures`` registries of the manuscript tables and figures;
* ``prose_numbers``      ``paper/sagmb/numbers.tex`` and the binding audit, from ``prose_numbers_spec`` (parts
  ``numbers_<part>.py``);
* ``bibliography``       per-document reference lists ``references_<doc>.tex`` from the curated ``references.tex``
  (only cited entries print) and the reference rules of the checker;
* ``checker``            literal numbers, forbidden words and the SAGMB format rules.

CLI: ``cd repo && PYTHONPATH=src python -m sagmb.make_paper_assets {numbers [--check],tables,figures,refs [--check],``
``check,all}``
(``all`` generates; ``check`` is the submission gate).
"""
