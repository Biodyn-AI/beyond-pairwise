from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sagmb.data import extracted as ex


def _rand(n=40, p=15, seed=0):
    rng = np.random.default_rng(seed)
    X = sp.random(n, p, density=0.3, random_state=seed, data_rvs=lambda k: rng.integers(1, 50, k)).tocsr()
    return X.astype(np.int32)


def test_writer_append_and_read_round_trip(tmp_path):
    X = _rand()
    w = ex.CSRWriter(tmp_path / "c.h5", X.shape[1], "decontx")
    for a in range(0, X.shape[0], 7):
        w.append(X[a:a + 7])
    w.close({"source_sha256": "x"})
    Y = ex.read_counts("d", "decontx", path=tmp_path / "c.h5")
    assert (Y != X).nnz == 0
    rows = [5, 3, 3, 39, 0]
    np.testing.assert_array_equal(ex.read_counts("d", "decontx", rows=rows, path=tmp_path / "c.h5").toarray(),
                                  X[rows].toarray())
    np.testing.assert_array_equal(ex.read_counts("d", "decontx", rows=[1, 2], genes=[4, 0],
                                                 path=tmp_path / "c.h5").toarray(), X[[1, 2]][:, [4, 0]].toarray())


def test_writer_resume_truncates_uncommitted_rows(tmp_path):
    X = _rand(30)
    w = ex.CSRWriter(tmp_path / "c.h5", X.shape[1], "raw")
    w.append(X[:10])
    w.flush()
    state = w.state()
    w.append(X[10:17])                     # written after the checkpoint, then "crash"
    w.h.close()
    w2 = ex.CSRWriter(tmp_path / "c.h5", X.shape[1], "raw", resume=state)
    w2.append(X[10:])
    w2.close()
    assert (ex.read_counts("d", "raw", path=tmp_path / "c.h5") != X).nnz == 0


def test_incomplete_file_is_refused(tmp_path):
    w = ex.CSRWriter(tmp_path / "c.h5", 3, "raw")
    w.append(sp.csr_matrix(np.eye(3, dtype=np.int32)))
    w.close(complete=False)
    with pytest.raises(RuntimeError):
        ex.read_counts("d", "raw", path=tmp_path / "c.h5")


def test_writer_rejects_non_integer_counts(tmp_path):
    w = ex.CSRWriter(tmp_path / "c.h5", 2, "raw")
    with pytest.raises(ValueError):
        w.append(sp.csr_matrix(np.array([[0.5, 1.0]])))


def test_log1p_cp10k_and_size_factors():
    Y = sp.csr_matrix(np.array([[0, 2, 8], [5, 0, 5]], dtype=np.int32))
    lib = np.array([10.0, 10.0])
    x = ex.log1p_cp10k(Y, lib).toarray()
    np.testing.assert_allclose(x, np.log1p(1e4 * Y.toarray() / 10.0), rtol=1e-6)
    np.testing.assert_allclose(ex.size_factors([1, 2, 4]), [0.5, 1, 2])
    with pytest.raises(ValueError):
        ex.log1p_cp10k(Y, np.array([10.0, 0.0]))


@pytest.mark.parametrize("sym,cls", [
    ("IGHG1", "ig"), ("IGKC", "ig"), ("IGLC2", "ig"), ("JCHAIN", "ig"), ("IGHV3-23", "ig"), ("IGLL5", "ig"),
    ("HBB", "hb"), ("HBA2", "hb"), ("HBEGF", ""), ("HBP1", ""),
    ("MT-CO1", "mt"), ("MTOR", ""),
    ("RPL13A", "rp"), ("RPS4X", "rp"), ("RPS4Y1", "rp"), ("RPS6KA1", ""), ("RPLP0", "rp"), ("RPLP2", "rp"),
    ("RPSA", "rp"), ("RPL36AL", "rp"), ("RPL21P28", "rp"), ("RPS19BP1", ""), ("RPL17-C18orf32", ""),
    ("IGF1", ""), ("IGFBP7", ""), ("STAT1", ""), ("IGHMBP2", ""), ("IGLON5", ""), ("IGHM", "ig"),
    ("IGHD1-26", "ig"), ("IGKV1-5", "ig"), ("IGHA1", "ig"), ("IGLC7", "ig"),
])
def test_gene_classes(sym, cls):
    assert ex.gene_class(sym) == cls


def test_runs():
    assert ex._runs(np.array([1, 2, 3, 7, 8, 10])) == [(1, 4), (7, 9), (10, 11)]
    assert ex._runs(np.array([], dtype=int)) == []


def test_library_from_counts_sums_the_library_genes(tmp_path):
    X = _rand(37, 15, seed=3).tolil()
    X[4, :] = 0                                         # empty rows inside and at the end of a piece
    X[36, :] = 0
    X = X.tocsr()
    genes = pd.DataFrame({"gene_class": ["", "rp", "", "ig", "", "", "mt", "", "hb", "", "", "", "rp", "", ""]})
    ex.write_csr(tmp_path / "c.h5", X, "raw")
    want = X.toarray()[:, (genes["gene_class"] == "").to_numpy()].sum(1)
    for chunk in (1, 7, 50, 1 << 24):                   # pieces smaller than a row, a few rows, the whole file
        got = ex.library_from_counts("d", "raw", path=tmp_path / "c.h5", genes=genes, chunk=chunk)
        assert got.dtype == np.int64
        np.testing.assert_array_equal(got, want)
    with pytest.raises(ValueError, match="columns"):
        ex.library_from_counts("d", "raw", path=tmp_path / "c.h5", genes=genes.iloc[:10])
    w = ex.CSRWriter(tmp_path / "i.h5", 15, "raw")
    w.append(X)
    w.close(complete=False)
    with pytest.raises(RuntimeError, match="incomplete"):
        ex.library_from_counts("d", "raw", path=tmp_path / "i.h5", genes=genes)


def test_genes_sha256_ties_a_count_file_to_its_genes(tmp_path):
    genes = pd.DataFrame({"source_col": np.arange(3, 18), "gene_class": [""] * 15})
    other = genes.assign(source_col=genes["source_col"].to_numpy()[::-1])
    assert ex.genes_sha256(genes) == ex.genes_sha256(genes.copy()) != ex.genes_sha256(other)
    assert ex.genes_sha256(genes) == ex.genes_sha256(genes.assign(gene_class="rp"))     # columns only
    X = _rand(20, 15, seed=4)
    ex.write_csr(tmp_path / "c.h5", X, "raw", {"genes_sha256": ex.genes_sha256(genes)})
    np.testing.assert_array_equal(ex.library_from_counts("d", "raw", path=tmp_path / "c.h5", genes=genes),
                                  X.toarray().sum(1))
    with pytest.raises(ValueError, match="other genes"):
        ex.library_from_counts("d", "raw", path=tmp_path / "c.h5", genes=other)


def test_read_identity(tmp_path):
    d = tmp_path / "kidney"
    d.mkdir()
    (d / "extract_meta.json").write_text(json.dumps({"identity": {"sha256": "x"}, "created": "t"}))
    assert ex.read_identity("kidney", d) == {"sha256": "x"}
    (d / "extract_meta.json").write_text(json.dumps({"created": "t"}))
    with pytest.raises(KeyError):
        ex.read_identity("kidney", d)
