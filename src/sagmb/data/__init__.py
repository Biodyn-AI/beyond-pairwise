"""Data layer of the SAGMB analysis.

``inputs``: registry of the regulatory references and the Tabula Sapiens source files (manifest with the SHA-256
of each file and the content hash of each reference table, hash-checked loaders).  The extraction, gene-universe
and per-block statistics stages build on it.
"""
