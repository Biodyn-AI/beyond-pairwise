# Scope of the methods search

PubMed ESearch and EFetch, queried 14 December 2026. All returned titles and abstracts were examined for approaches that estimate differences in correlation, compare temporal asymmetry, or characterize triangles in correlation networks. The three searches yielded 75 records (75 distinct PMIDs). The CSV records all hits and identifies those used to characterize representative approaches. A role of “other search hit” does not indicate poor methodological quality. We did not undertake a risk-of-bias assessment or pool effect sizes.

## State (25 records)

```text
((("differential co-expression"[tiab] OR "differential coexpression"[tiab] OR "differential correlation"[tiab]) AND ("single cell"[tiab] OR "single-cell"[tiab])) OR DGCA[ti]) AND ("1800/01/01"[dp] : "2026/12/14"[dp])
```

## Lag (5 records)

```text
((pseudotime[tiab] OR "pseudo-time"[tiab]) AND ("time-lagged"[tiab] OR "lagged correlation"[tiab] OR "lead-lag"[tiab] OR "Granger causality"[tiab]) AND ("gene regulatory"[tiab] OR coexpression[tiab] OR "co-expression"[tiab])) AND ("1800/01/01"[dp] : "2026/12/14"[dp])
```

## Motif (45 records)

```text
((("correlation network"[tiab] OR "correlation networks"[tiab] OR "co-expression networks"[tiab] OR "coexpression networks"[tiab]) AND ("network motifs"[tiab] OR "feed-forward loops"[tiab] OR "clustering coefficient"[tiab] OR "clustering coefficients"[tiab] OR "degree-preserving"[tiab]))) AND ("1800/01/01"[dp] : "2026/12/14"[dp])
```

## Supplementary sources

We used citation chaining and targeted primary-source searches for methods that the PubMed keyword searches omit, especially LEAP, memento, time-series symmetry tests, constrained graph randomization and the PC algorithm. These sources appear with their DOIs or publisher records in the manuscript bibliography. The numerical comparisons are restricted to specified implementations and endpoints.

We also checked the author's publications separately by name in PubMed and against Crossref and publisher records, including recently published articles on protocol dependence, transfer across tissues and sparse-autoencoder features. This author search is not part of the methods-search counts.
