"""Real-design inputs of the C3 simulation and the table that holds them (``sim_motifs_inputs.csv``).

One-gene and design quantities of the immune data only: no count matrix is opened and no quantity of two genes
(correlation, eigenvalue, network, motif count) is read, so the dependence structure of every arm is synthetic.
:func:`build` is the only function that reads real files; the simulator reads the table (:func:`read`).

Keys followed:

* ``sim.motifs_real_design_inputs``: (i) the detection pools: the dataset-level detection of the immune TFs in U
  and of the immune non-TF genes in U (``dataset_genes.parquet``; 785 and 9,805 genes), each pool in Ensembl-id
  order; (ii) per analysis state c, L_c = the median library and sigma_c = ln(q75 / q25) / 1.349
  (``design_libraries.csv``; immune, 10x 3', regime-eligible states), the arm-A within-state log-SD
  sqrt(max(sigma_c^2 - 0.2^2, 0.05^2)), and for the arms without states L = the geometric mean of the L_c and
  sigma_l = the root mean square of the sigma_c, both weighted by the state shares of (iv); (iii) s_hub = the share
  of the immune E_ref pairs whose TF is among the ceil(0.1 |T|) TFs of U with the largest E_ref degree (ties by
  Ensembl id); (iv) the donor x state counts of the immune C3 subsample, their rescaling to another n by largest
  remainder over the donor x state groups (ties by donor id, then state) and the state shares of the subsample;
  the table with, for every quantity, its source file, that file's SHA-256 and its derivation;
* ``motifs.cells``: the C3 subsample: block b of the eligible 10x 3' blocks of the regime-eligible states, with
  N_b in-cap cells, gets the largest-remainder rounding of 20,000 N_b / sum N_b, ties of the remainder in the
  code-point order of block_id (``design_blocks.csv``);
* ``shared.edge_sets``: E_ref = the reference pairs mapped to genes (symbol, else feature name; TF != target) with
  the TF a listed TF in U and the target in U, built as ``sagmb.data.design_sets`` builds it;
* ``sim.design_inputs``: the real files are the pinned design tables and the pinned dataset-level gene table,
  opened through ``sagmb.data.pinning.pinned_path``, and the reference table that the inputs manifest pins.

The table (:func:`rows`, :func:`write`, :func:`read`) is long, one row per value, every column text: ``quantity``,
``ensembl_id`` and ``is_tf`` (detection rows), ``donor`` and ``state`` (rows of a donor, a state or a group),
``value`` (an integer as an integer, a float in shortest round-trip decimal), ``source``, ``sha256`` (several files
joined by '; ') and ``derivation``.  The detection pools are written in full, one row per gene of U, so the table
alone fixes the generator inputs; :func:`read` rebuilds the same object and refuses a table that :func:`rows`
would not write, or in which a derived row does not follow, within a relative 1e-9, from the rows it derives
from (:func:`derived_values`).

Readings, where the texts are silent: states keep the names of the design tables (with their commas) and are
listed in the order in which the key prints them, by decreasing subsample count (ties by name); donors are listed
by id in code-point order (TSP1, TSP10, ..., TSP2, ...), the order of the ties; the E_ref degree of a TF is the
number of E_ref pairs in which it is the TF, and among TFs with equal degree the smaller id is taken first; the
share weights of L and sigma_l are those of the n = 20,000 subsample; sums are correctly rounded
(``math.fsum``).
"""
from __future__ import annotations

import dataclasses
import math
import os
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from sagmb import common

DATASET = "immune"
STRATUM = "3p"                          # 10x 3' v3 (motifs.cells)
N_SUBSAMPLE = 20_000                    # cells of the immune C3 subsample (motifs.cells)
N_ARM_A = 4_000                         # cells of an arm-A dataset (sim.motifs_tier1)
IQR_DIVISOR = 1.349                     # sigma_c = ln(q75 / q25) / 1.349
# log-SD of the donor library factor exp(N(0, 0.2^2)) of sim.motifs_generator; the generator and the arm-A
# within-state SD below use this one value, so that the within-state variance of the log library is sigma_c^2
DONOR_LIBRARY_LOG_SD = 0.2
WITHIN_FLOOR = 0.05                     # floor of the arm-A within-state log-SD
HUB_FRACTION = Fraction(1, 10)          # the hub TFs are the ceil(0.1 |T|) TFs with the largest E_ref degree
U_COLUMN = "in_U_10pct"                 # membership of U at universe detection 0.10
GENE_COLUMNS = ["col", "ensembl_id", "symbol", "feature_name", "is_tf", U_COLUMN, "detection"]
TABLE_NAME = "sim_motifs_inputs.csv"
# a derived row of the table may differ from its recomputed value by this much (relative; absolute at zero): the
# last digits of log, exp and pow are not the same in every C library, and the table is read on other platforms
DERIVED_REL_TOL = 1e-9
DERIVED_ABS_TOL = 1e-12
COLUMNS = ("quantity", "ensembl_id", "is_tf", "donor", "state", "value", "source", "sha256", "derivation")
ROLES = ("genes", "libraries", "blocks", "reference", "universe")       # the files read, in the order of sources
SOURCE_JOIN = "; "

# quantity -> the files it is derived from
QUANTITY_ROLES = {
    "L_c": ("libraries",), "sigma_c": ("libraries",), "sigma_within": ("libraries",),
    "L": ("libraries", "blocks"), "sigma_l": ("libraries", "blocks"),
    "n_tf": ("genes", "universe"), "n_target": ("genes", "universe"),
    "n_ref_pairs": ("reference", "genes"), "n_hub": ("genes",), "n_hub_pairs": ("reference", "genes"),
    "s_hub": ("reference", "genes"),
    "state_share": ("blocks",), "subsample_count": ("blocks",), "arm_a_count": ("blocks",),
    "detection": ("genes",),
}


# ----------------------------------------------------------------------------
# The inputs
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Inputs:
    """The real-design inputs of the C3 generator (arrays are read-only).

    ``det_tf`` and ``det_target``: the detection pools (i), in the Ensembl-id order of ``tf_ids`` and
    ``target_ids``.  ``states``: the analysis states in the order of (iv), by decreasing subsample count; ``L_c``,
    ``sigma_c`` and ``sigma_within`` (the arm-A within-state log-SD) per state, ``L`` and ``sigma_l`` pooled (ii).
    ``s_hub`` (iii) = ``n_hub_pairs`` / ``n_ref_pairs``, the share of the E_ref pairs whose TF is one of the
    ``n_hub`` hub TFs.  ``donors``: the donor ids in code-point order; ``subsample_counts``: the donor x state
    counts of the C3 subsample (donors in rows); ``state_shares``: the state shares of the subsample (iv).
    ``sources``: (role, listed path, SHA-256) of each file read, roles ``ROLES``.
    """
    det_tf: np.ndarray
    det_target: np.ndarray
    states: tuple[str, ...]
    L_c: np.ndarray
    sigma_c: np.ndarray
    sigma_within: np.ndarray
    L: float
    sigma_l: float
    s_hub: float
    donors: tuple[str, ...]
    subsample_counts: np.ndarray
    state_shares: np.ndarray
    tf_ids: tuple[str, ...]
    target_ids: tuple[str, ...]
    n_hub: int
    n_hub_pairs: int
    n_ref_pairs: int
    sources: tuple[tuple[str, str, str], ...]

    def __post_init__(self):
        for name, dtype in (("det_tf", np.float64), ("det_target", np.float64), ("L_c", np.float64),
                            ("sigma_c", np.float64), ("sigma_within", np.float64), ("state_shares", np.float64),
                            ("subsample_counts", np.int64)):
            a = np.array(getattr(self, name), dtype=dtype)
            a.setflags(write=False)
            object.__setattr__(self, name, a)
        for name in ("states", "donors", "tf_ids", "target_ids"):
            object.__setattr__(self, name, tuple(str(x) for x in getattr(self, name)))
        for name in ("L", "sigma_l", "s_hub"):
            object.__setattr__(self, name, float(getattr(self, name)))
        for name in ("n_hub", "n_hub_pairs", "n_ref_pairs"):
            object.__setattr__(self, name, int(getattr(self, name)))
        object.__setattr__(self, "sources", tuple((str(r), str(p), str(h)) for r, p, h in self.sources))
        n_states = len(self.states)
        if (self.det_tf.shape != (len(self.tf_ids),) or self.det_target.shape != (len(self.target_ids),)
                or self.subsample_counts.shape != (len(self.donors), n_states)
                or any(getattr(self, k).shape != (n_states,)
                       for k in ("L_c", "sigma_c", "sigma_within", "state_shares"))
                or tuple(r for r, _, _ in self.sources) != ROLES):
            raise ValueError("the fields of the inputs do not fit each other")

    @property
    def n_subsample(self) -> int:
        """Cells of the subsample (20,000)."""
        return int(self.subsample_counts.sum())

    def composition(self, n: int) -> np.ndarray:
        """The donor x state counts of a dataset of ``n`` cells, int ``(donors, states)``: the subsample counts
        rescaled by largest remainder over the donor x state groups, ties by donor id, then state.
        ``composition(4000)`` is the arm-A design."""
        return compose(self.subsample_counts, self.donors, self.states, n)

    def equals(self, other: "Inputs") -> bool:
        """True when every field of the two objects is the same, floats bit for bit."""
        for f in dataclasses.fields(self):
            a, b = getattr(self, f.name), getattr(other, f.name)
            same = (a.dtype == b.dtype and np.array_equal(a, b)) if isinstance(a, np.ndarray) else a == b
            if not same:
                return False
        return True


# ----------------------------------------------------------------------------
# Largest remainder; the subsample and its composition (motifs.cells; (iv))
# ----------------------------------------------------------------------------


def largest_remainder(weights, total: int) -> np.ndarray:
    """Integer counts that sum to ``total``, proportional to ``weights``: the floors of total w_i / sum w, then one
    more for the largest fractional parts, ties in the order given.  Exact rational arithmetic (an integer or a
    Fraction exactly, a float at its binary value)."""
    w = [Fraction(int(x)) if isinstance(x, (int, np.integer)) else Fraction(x) for x in weights]
    s = sum(w)
    if total < 0 or s <= 0 or any(x < 0 for x in w):
        raise ValueError("largest remainder needs non-negative weights with a positive sum and a total >= 0")
    quota = [x * total / s for x in w]
    out = [math.floor(q) for q in quota]
    order = sorted(range(len(w)), key=lambda i: (-(quota[i] - out[i]), i))
    for i in order[: total - sum(out)]:
        out[i] += 1
    return np.array(out, dtype=np.int64)


def _flag(x) -> np.ndarray:
    """A true/false column of a stored table as a boolean array (True only for True or the text 'True')."""
    s = pd.Series(x)
    if s.dtype == bool:
        return s.to_numpy()
    return s.astype(str).str.strip().str.lower().eq("true").to_numpy()


def subsample(blocks: pd.DataFrame, n: int = N_SUBSAMPLE, dataset: str = DATASET) -> pd.DataFrame:
    """The block allocation of the C3 subsample (``motifs.cells``) from the rows of design_blocks.csv.

    The blocks are the eligible 10x 3' blocks of the regime-eligible states of ``dataset``, in the code-point order
    of block_id; block b with ``N_b`` in-cap cells gets ``n_b`` = the largest-remainder rounding of n N_b / sum N_b,
    ties of the remainder in that order.  Columns block_id, donor, state, N_b, n_b.
    """
    keep = ((blocks["dataset"] == dataset).to_numpy() & (blocks["stratum"] == STRATUM).to_numpy()
            & _flag(blocks["eligible"]) & _flag(blocks["regime_eligible"]))
    b = blocks[keep]
    ids = b["block_id"].astype(str).tolist()
    if len(set(ids)) != len(ids) or not ids:
        raise ValueError(f"{dataset}: the eligible blocks need distinct ids, and at least one block")
    order = sorted(range(len(ids)), key=ids.__getitem__)            # str comparison is by code point
    b = b.iloc[order]
    out = pd.DataFrame({"block_id": b["block_id"].astype(str).to_numpy(), "donor": b["donor"].astype(str).to_numpy(),
                        "state": b["state"].astype(str).to_numpy(), "N_b": b["n_in_cap"].to_numpy(np.int64)})
    out["n_b"] = largest_remainder(out["N_b"].tolist(), n)
    return out


def donor_state_counts(sub: pd.DataFrame) -> tuple[tuple[str, ...], tuple[str, ...], np.ndarray]:
    """(donors, states, counts) of a block allocation: the donors with a subsample cell in code-point order of
    their ids, the states with a subsample cell by decreasing count (ties by name), and the int array
    ``(donors, states)`` of the summed n_b."""
    cell_counts: Counter = Counter()
    for donor, state, n_b in zip(sub["donor"], sub["state"], sub["n_b"]):
        cell_counts[(str(donor), str(state))] += int(n_b)
    by_donor, by_state = Counter(), Counter()
    for (donor, state), v in cell_counts.items():
        by_donor[donor] += v
        by_state[state] += v
    donors = tuple(sorted(d for d, v in by_donor.items() if v > 0))
    states = tuple(sorted((s for s, v in by_state.items() if v > 0), key=lambda s: (-by_state[s], s)))
    counts = np.array([[cell_counts.get((d, s), 0) for s in states] for d in donors], dtype=np.int64)
    return donors, states, counts


def compose(counts, donors, states, n: int) -> np.ndarray:
    """``counts`` (donors x states) rescaled to ``n`` cells by largest remainder over the donor x state groups,
    ties by donor id, then state name (code-point order)."""
    counts = np.asarray(counts)
    groups = sorted((str(donors[d]), str(states[s]), d, s) for d in range(counts.shape[0])
                    for s in range(counts.shape[1]))
    alloc = largest_remainder([int(counts[d, s]) for _, _, d, s in groups], int(n))
    out = np.zeros(counts.shape, dtype=np.int64)
    for (_, _, d, s), a in zip(groups, alloc):
        out[d, s] = a
    return out


# ----------------------------------------------------------------------------
# Libraries (ii)
# ----------------------------------------------------------------------------


def state_libraries(libraries: pd.DataFrame, dataset: str = DATASET) -> pd.DataFrame:
    """L_c = lib_decontx_nondom_median and sigma_c = ln(q75 / q25) / 1.349 of the 10x 3' rows of the
    regime-eligible states of ``dataset`` in design_libraries.csv, indexed by state."""
    keep = ((libraries["dataset"] == dataset).to_numpy() & (libraries["stratum"] == STRATUM).to_numpy()
            & _flag(libraries["regime_eligible"]))
    t = libraries[keep]
    q25, q75 = t["lib_decontx_nondom_q25"].to_numpy(float), t["lib_decontx_nondom_q75"].to_numpy(float)
    out = pd.DataFrame({"L_c": t["lib_decontx_nondom_median"].to_numpy(float),
                        "sigma_c": [math.log(b / a) / IQR_DIVISOR for a, b in zip(q25, q75)]},
                       index=pd.Index(t["state"].astype(str), name="state"))
    if not out.index.is_unique or not len(out):
        raise ValueError(f"{dataset}: design_libraries.csv needs one 10x 3' row per regime-eligible state")
    return out


def within_state_sd(sigma_c) -> np.ndarray:
    """The arm-A within-state log-SD sqrt(max(sigma_c^2 - 0.2^2, 0.05^2)): with the donor library factor
    exp(N(0, 0.2^2)) the within-state variance of the log library is sigma_c^2 (``DONOR_LIBRARY_LOG_SD``,
    ``WITHIN_FLOOR``)."""
    return np.array([math.sqrt(max(float(s) ** 2 - DONOR_LIBRARY_LOG_SD ** 2, WITHIN_FLOOR ** 2))
                     for s in sigma_c])


def pooled_library(L_c, sigma_c, shares) -> tuple[float, float]:
    """(L, sigma_l) of the arms without states: the geometric mean of the L_c and the root mean square of the
    sigma_c, both weighted by the state shares."""
    total = math.fsum(float(w) for w in shares)
    log_l = math.fsum(float(w) * math.log(float(x)) for w, x in zip(shares, L_c)) / total
    mean_sq = math.fsum(float(w) * float(s) ** 2 for w, s in zip(shares, sigma_c)) / total
    return math.exp(log_l), math.sqrt(mean_sq)


# ----------------------------------------------------------------------------
# Detection pools (i) and the hub share (iii)
# ----------------------------------------------------------------------------


def detection_pools(genes: pd.DataFrame) -> tuple[tuple[str, ...], np.ndarray, tuple[str, ...], np.ndarray]:
    """(tf_ids, det_tf, target_ids, det_target): the dataset-level detection of the TFs in U and of the non-TF
    genes in U, each pool in Ensembl-id order (code point).  One-gene values of the dataset-level gene table."""
    u = genes[_flag(genes[U_COLUMN])]
    ids = u["ensembl_id"].astype(str).tolist()
    det = u["detection"].to_numpy(float)
    is_tf = _flag(u["is_tf"])
    if len(set(ids)) != len(ids):
        raise ValueError("the genes of U need distinct Ensembl ids")
    if not (np.isfinite(det).all() and (det > 0).all() and (det <= 1).all()):
        raise ValueError("the detection of a gene of U is a number in (0, 1]")
    order = sorted(range(len(ids)), key=ids.__getitem__)
    tf = [i for i in order if is_tf[i]]
    target = [i for i in order if not is_tf[i]]
    return (tuple(ids[i] for i in tf), det[tf], tuple(ids[i] for i in target), det[target])


def reference_edges(genes: pd.DataFrame, reference: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """E_ref of ``shared.edge_sets`` as Ensembl ids (TF, target): the reference pairs (columns tf_symbol,
    target_symbol) mapped to the genes by ``marginals.map_reference_pairs`` (symbol, else feature name; TF !=
    target), with the TF a listed TF in U and the target in U.  A list of pairs: no statistic of two genes."""
    from sagmb.data import marginals as mg          # lazy: only the build reads the reference
    if not np.array_equal(genes["col"].to_numpy(), np.arange(len(genes))):
        raise ValueError("the gene table is not in gene column order")
    a, b, _ = mg.map_reference_pairs(reference, genes)
    is_tf, in_u = _flag(genes["is_tf"]), _flag(genes[U_COLUMN])
    keep = is_tf[a] & in_u[a] & in_u[b]
    ids = genes["ensembl_id"].astype(str).to_numpy()
    return ids[a[keep]], ids[b[keep]]


def hub_tfs(pair_tfs, tf_ids, fraction=HUB_FRACTION) -> list[str]:
    """The ceil(fraction x |T|) TFs of ``tf_ids`` (T) with the largest degree, the degree of a TF being the number
    of entries of ``pair_tfs`` (the TF of each E_ref pair) equal to it; a TF without a pair has degree 0; among
    TFs of equal degree the smaller id (code point) comes first."""
    tf_ids = [str(t) for t in tf_ids]
    degree = Counter(str(t) for t in pair_tfs)
    if set(degree) - set(tf_ids):
        raise ValueError("the TF of a pair is not in T")
    n_hub = math.ceil(Fraction(fraction) * len(tf_ids))
    return sorted(tf_ids, key=lambda t: (-degree[t], t))[:n_hub]


def hub_share(pair_tfs, tf_ids, fraction=HUB_FRACTION) -> tuple[float, int, int, int]:
    """(s_hub, n_hub, n_hub_pairs, n_pairs): the share of the pairs whose TF is one of the hub TFs
    (:func:`hub_tfs`), the number of hub TFs, the pairs of the hub TFs and all pairs."""
    pair_tfs = [str(t) for t in pair_tfs]
    if not pair_tfs:
        raise ValueError("s_hub needs at least one pair")
    hubs = set(hub_tfs(pair_tfs, tf_ids, fraction))
    n_hub_pairs = sum(t in hubs for t in pair_tfs)
    return n_hub_pairs / len(pair_tfs), len(hubs), n_hub_pairs, len(pair_tfs)


# ----------------------------------------------------------------------------
# Build from the real files
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Sources:
    """Where the real files are: the folder of the design tables, the folder of the marginals outputs, and
    (tests) reference pairs that replace the pinned reference table.  ``pinned``: the files are opened through
    ``pinning.pinned_path``, which refuses a file whose hash differs from its pinned one."""
    tables: Path
    marginals: Path
    reference: pd.DataFrame | None = None
    pinned: bool = True


def sources(tables: Path | None = None, marginals: Path | None = None,
            reference: pd.DataFrame | None = None) -> Sources:
    """The default locations (``common.TABLES``, ``common.OUT / 'marginals'``, the pinned reference), each
    replaceable; the files of a replaced location are read as they are, without the pinned-input reader."""
    return Sources(tables=Path(tables) if tables is not None else common.TABLES,
                   marginals=Path(marginals) if marginals is not None else common.OUT / "marginals",
                   reference=reference, pinned=tables is None and marginals is None)


def _file(src: Sources, role: str, dataset: str = DATASET) -> tuple[Path, tuple[str, str, str]]:
    """The file of a role and its record (role, listed path, SHA-256 of its bytes)."""
    name = {"blocks": "design_blocks.csv", "libraries": "design_libraries.csv", "universe": "design_universe.csv",
            "genes": "dataset_genes.parquet"}[role]
    if role == "genes":
        path, listed = src.marginals / dataset / name, f"{{OUT}}/marginals/{dataset}/{name}"
    else:
        path, listed = src.tables / name, f"{{TABLES}}/{name}"
    if src.pinned:
        from sagmb.data import pinning              # lazy: the simulator reads the table, not the real files
        path = pinning.pinned_path(path)
    return path, (role, listed, common.sha256_file(path))


def _reference(src: Sources) -> tuple[pd.DataFrame, tuple[str, str, str]]:
    """The reference pairs and their record: the table that the inputs manifest pins by its SHA-256 (read by the
    hash-checked loader), or the pairs supplied with the sources."""
    if src.reference is not None:
        return src.reference, ("reference", "supplied reference pairs", "")
    from sagmb.data import inputs as reference_inputs
    from sagmb.data import marginals as mg
    pairs = mg.reference_pairs()                    # inputs.load_collectri: refuses a file whose hash differs
    entry = reference_inputs.read_manifest()["references"]["collectri"]
    return pairs, ("reference", f"{{INPUTS}}/{entry['file']}", str(entry["sha256"]))


def build(src: Sources | None = None, dataset: str = DATASET) -> Inputs:
    """The inputs from the pinned files: design_blocks.csv, design_libraries.csv, design_universe.csv, the
    dataset-level gene table of the marginals stage and the reference table."""
    src = src or sources()
    records = {}
    path, records["blocks"] = _file(src, "blocks", dataset)
    donors, states, counts = donor_state_counts(subsample(pd.read_csv(path), dataset=dataset))
    path, records["libraries"] = _file(src, "libraries", dataset)
    lib = state_libraries(pd.read_csv(path), dataset)
    if set(lib.index) != set(states):
        raise ValueError(f"{dataset}: design_libraries.csv and the C3 subsample name different analysis states")
    lib = lib.loc[list(states)]
    shares = counts.sum(axis=0) / counts.sum()
    L, sigma_l = pooled_library(lib["L_c"], lib["sigma_c"], shares)

    path, records["genes"] = _file(src, "genes", dataset)
    genes = pd.read_parquet(path, columns=GENE_COLUMNS)
    tf_ids, det_tf, target_ids, det_target = detection_pools(genes)
    path, records["universe"] = _file(src, "universe", dataset)
    u = pd.read_csv(path)
    u = u[(u["dataset"] == dataset) & u["state"].astype(str).str.startswith("U (")]
    listed = (int(u["n_tfs_10pct"].iloc[0]), int(u["n_genes_10pct"].iloc[0])) if len(u) == 1 else None
    if listed != (len(tf_ids), len(tf_ids) + len(target_ids)):
        raise ValueError(f"{dataset}: the gene table has {len(tf_ids)} TFs among {len(tf_ids) + len(target_ids)} "
                         f"genes of U, design_universe.csv states {listed}")
    reference, records["reference"] = _reference(src)
    pair_tf, _ = reference_edges(genes, reference)
    s_hub, n_hub, n_hub_pairs, n_ref_pairs = hub_share(pair_tf, tf_ids)
    return Inputs(det_tf=det_tf, det_target=det_target, states=states, L_c=lib["L_c"].to_numpy(),
                  sigma_c=lib["sigma_c"].to_numpy(), sigma_within=within_state_sd(lib["sigma_c"]), L=L,
                  sigma_l=sigma_l, s_hub=s_hub, donors=donors, subsample_counts=counts, state_shares=shares,
                  tf_ids=tf_ids, target_ids=target_ids, n_hub=n_hub, n_hub_pairs=n_hub_pairs,
                  n_ref_pairs=n_ref_pairs, sources=tuple(records[r] for r in ROLES))


# ----------------------------------------------------------------------------
# The table
# ----------------------------------------------------------------------------


def table_path() -> Path:
    """``data/sagmb/tables/sim_motifs_inputs.csv``."""
    return common.TABLES / TABLE_NAME


def fmt(v) -> str:
    """A value as the table writes it: an integer as an integer, a float in its shortest decimal that reads back
    to the same float (``repr``)."""
    if isinstance(v, (bool, np.bool_)):
        return "True" if v else "False"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(f"not a finite value: {v!r}")
    return repr(f)


def rows(inp: Inputs) -> pd.DataFrame:
    """The table of the inputs: one row per value, columns ``COLUMNS``, every column text.  Order: the library
    values per state, the pooled library, the pool sizes, the hub share with its counts, the state shares, the
    subsample and arm-A counts of the donor x state groups with cells, then the detection pools (TFs, then
    non-TF genes, each in Ensembl-id order)."""
    files = {role: (path, sha) for role, path, sha in inp.sources}
    out: list[tuple] = []

    def add(quantity: str, value, derivation: str, ensembl_id: str = "", is_tf: str = "", donor: str = "",
            state: str = "") -> None:
        roles = QUANTITY_ROLES[quantity]
        out.append((quantity, ensembl_id, is_tf, donor, state, fmt(value),
                    SOURCE_JOIN.join(files[r][0] for r in roles), SOURCE_JOIN.join(files[r][1] for r in roles),
                    derivation))

    n_sub, n_states = inp.n_subsample, len(inp.states)
    for quantity, values, derivation in (
            ("L_c", inp.L_c, "lib_decontx_nondom_median of the 10x 3' row of the state"),
            ("sigma_c", inp.sigma_c, f"ln(lib_decontx_nondom_q75 / lib_decontx_nondom_q25) / {IQR_DIVISOR} of the "
                                     "10x 3' row of the state"),
            ("sigma_within", inp.sigma_within,
             f"arm A: sqrt(max(sigma_c^2 - {DONOR_LIBRARY_LOG_SD}^2, {WITHIN_FLOOR}^2))")):
        for state, v in zip(inp.states, values):
            add(quantity, v, derivation, state=state)
    weights = f"weighted by the shares of the {n_states} states in the C3 subsample"
    add("L", inp.L, f"geometric mean of the L_c, {weights}")
    add("sigma_l", inp.sigma_l, f"root mean square of the sigma_c, {weights}")
    add("n_tf", len(inp.tf_ids), f"listed TFs in U ({U_COLUMN}), equal to n_tfs_10pct of the U row")
    add("n_target", len(inp.target_ids), f"non-TF genes in U ({U_COLUMN}); with the TFs, n_genes_10pct of the U row")
    add("n_ref_pairs", inp.n_ref_pairs, "E_ref: non-complex reference pairs mapped to genes (symbol, else feature "
                                        "name; TF != target) with the TF a listed TF in U and the target in U")
    add("n_hub", inp.n_hub, f"ceil({HUB_FRACTION} x n_tf): the TFs of U with the largest E_ref degree (pairs as "
                            "the TF; without a pair 0; ties by Ensembl id)")
    add("n_hub_pairs", inp.n_hub_pairs, "E_ref pairs whose TF is one of the n_hub TFs")
    add("s_hub", inp.s_hub, "n_hub_pairs / n_ref_pairs")
    for state, v in zip(inp.states, inp.state_shares):
        add("state_share", v, f"cells of the state in the C3 subsample / {n_sub}", state=state)
    blocks = (f"eligible 10x 3' blocks of the regime-eligible states: largest-remainder rounding of {n_sub} "
              "n_in_cap / sum n_in_cap per block (ties in the code-point order of block_id), summed over the "
              "blocks of the donor and state")
    arm_a = (f"subsample_count rescaled to n = {N_ARM_A} by largest remainder over the donor x state groups (ties "
             "by donor id, then state)")
    for quantity, counts, derivation in (("subsample_count", inp.subsample_counts, blocks),
                                         ("arm_a_count", inp.composition(N_ARM_A), arm_a)):
        for d, donor in enumerate(inp.donors):
            for s, state in enumerate(inp.states):
                if counts[d, s] > 0:
                    add(quantity, counts[d, s], derivation, donor=donor, state=state)
    for flag, ids, det in (("True", inp.tf_ids, inp.det_tf), ("False", inp.target_ids, inp.det_target)):
        for gene, v in zip(ids, det):
            add("detection", v, f"dataset-level detection of a gene in U ({U_COLUMN})", ensembl_id=gene, is_tf=flag)
    return pd.DataFrame(out, columns=list(COLUMNS))


def write(inp: Inputs, path: Path) -> Path:
    """Write the table of :func:`rows` to ``path`` (LF line ends, no index); the bytes are a function of the
    inputs alone."""
    path = Path(path)
    common.ensure_dir(path.parent)
    tmp = Path(str(path) + ".tmp")
    rows(inp).to_csv(tmp, index=False, lineterminator="\n")
    os.replace(tmp, path)
    return path


def _same_table(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return (a.shape == b.shape and list(a.columns) == list(b.columns)
            and bool((a.to_numpy(dtype=object) == b.to_numpy(dtype=object)).all()))


def derived_values(inp: Inputs) -> dict[str, list[float]]:
    """The values of the rows that follow from other rows of the table, recomputed from those rows:
    ``state_share`` from the subsample counts, ``sigma_within`` from sigma_c, ``L`` and ``sigma_l`` from L_c,
    sigma_c and those shares, ``n_hub`` from the number of TFs in the pool and ``s_hub`` from n_hub_pairs and
    n_ref_pairs; each by the function and in the arithmetic that :func:`build` uses."""
    counts = inp.subsample_counts
    if counts.sum() <= 0 or inp.n_ref_pairs <= 0:
        raise ValueError("the subsample needs cells and E_ref needs pairs")
    shares = counts.sum(axis=0) / counts.sum()
    L, sigma_l = pooled_library(inp.L_c, inp.sigma_c, shares)
    return {"state_share": [float(v) for v in shares],
            "sigma_within": [float(v) for v in within_state_sd(inp.sigma_c)],
            "L": [L], "sigma_l": [sigma_l],
            "n_hub": [math.ceil(HUB_FRACTION * len(inp.tf_ids))],
            "s_hub": [inp.n_hub_pairs / inp.n_ref_pairs]}


def read(path: Path | None = None) -> Inputs:
    """The inputs from the table alone (default: :func:`table_path`).

    Refused: a table that :func:`rows` would not write from the object read (other columns, an unknown or missing
    quantity, rows added, dropped or out of place, pool sizes or arm-A counts that differ from those of the
    detection rows and of the subsample counts), and a table in which a row of ``state_share``, ``sigma_within``,
    ``L``, ``sigma_l``, ``n_hub`` or ``s_hub`` differs from the value recomputed from the rows it derives from
    (:func:`derived_values`) by more than a relative ``DERIVED_REL_TOL`` = 1e-9 (an absolute ``DERIVED_ABS_TOL``
    = 1e-12 for a value at zero).  The tolerance is there for the last digits of log, exp and pow, which differ
    between C libraries, so that a table written on one platform is read on another; the object always holds
    the values of the table, never the recomputed ones.  The values that come from the real files (detections,
    L_c, sigma_c, the subsample counts, n_hub_pairs, n_ref_pairs) and the order of the state rows and of the gene
    rows are taken as written.
    """
    path = Path(path) if path is not None else table_path()
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    if tuple(t.columns) != COLUMNS:
        raise ValueError(f"{path.name}: columns {list(t.columns)} != {list(COLUMNS)}")
    by = {q: g for q, g in t.groupby("quantity", sort=False)}

    def one(quantity: str) -> str:
        g = by.get(quantity)
        if g is None or len(g) != 1:
            raise ValueError(f"{path.name}: one row of {quantity!r} is needed")
        return g["value"].iloc[0]

    def per_state(quantity: str, states: tuple[str, ...]) -> list[float]:
        g = by.get(quantity)
        if g is None or tuple(g["state"]) != states:
            raise ValueError(f"{path.name}: the rows of {quantity!r} do not list the states of 'state_share'")
        return [float(v) for v in g["value"]]

    for quantity in ("state_share", "subsample_count", "detection"):
        if quantity not in by:
            raise ValueError(f"{path.name}: no row of {quantity!r}")
    states = tuple(by["state_share"]["state"])
    groups = by["subsample_count"]
    donors = tuple(sorted(set(groups["donor"])))
    counts = np.zeros((len(donors), len(states)), dtype=np.int64)
    d_index, s_index = {d: i for i, d in enumerate(donors)}, {s: i for i, s in enumerate(states)}
    for donor, state, v in zip(groups["donor"], groups["state"], groups["value"]):
        if state not in s_index:
            raise ValueError(f"{path.name}: a subsample count of the unlisted state {state!r}")
        counts[d_index[donor], s_index[state]] = int(v)
    det = by["detection"]
    tf = (det["is_tf"] == "True").to_numpy()
    files = {}
    for role, quantity in (("genes", "detection"), ("libraries", "L_c"), ("blocks", "state_share"),
                           ("reference", "s_hub"), ("universe", "n_tf")):
        g = by.get(quantity)
        if g is None:
            raise ValueError(f"{path.name}: no row of {quantity!r}")
        k = QUANTITY_ROLES[quantity].index(role)
        paths, shas = g["source"].iloc[0].split(SOURCE_JOIN), g["sha256"].iloc[0].split(SOURCE_JOIN)
        if len(paths) != len(QUANTITY_ROLES[quantity]) or len(shas) != len(paths):
            raise ValueError(f"{path.name}: the sources of {quantity!r} are not those of its derivation")
        files[role] = (role, paths[k], shas[k])
    values = np.array([float(v) for v in det["value"]])
    out = Inputs(det_tf=values[tf], det_target=values[~tf],
                 states=states, L_c=per_state("L_c", states), sigma_c=per_state("sigma_c", states),
                 sigma_within=per_state("sigma_within", states), L=float(one("L")), sigma_l=float(one("sigma_l")),
                 s_hub=float(one("s_hub")), donors=donors, subsample_counts=counts,
                 state_shares=per_state("state_share", states), tf_ids=tuple(det["ensembl_id"][tf]),
                 target_ids=tuple(det["ensembl_id"][~tf]), n_hub=int(one("n_hub")),
                 n_hub_pairs=int(one("n_hub_pairs")), n_ref_pairs=int(one("n_ref_pairs")),
                 sources=tuple(files[r] for r in ROLES))
    if not _same_table(rows(out), t):
        raise ValueError(f"{path.name} is not the table of the inputs it holds (rows changed, added or reordered)")
    for quantity, want in derived_values(out).items():
        for text, value in zip(by[quantity]["value"], want):
            if not math.isclose(float(text), value, rel_tol=DERIVED_REL_TOL, abs_tol=DERIVED_ABS_TOL):
                raise ValueError(f"{path.name}: a row of {quantity!r} holds {text}, which does not follow from the "
                                 f"rows it derives from ({fmt(value)})")
    return out


# ----------------------------------------------------------------------------
# Synthetic inputs (tests of other modules)
# ----------------------------------------------------------------------------


def synthetic(seed: int = 0, n_tf: int = 785, n_target: int = 9805, n_donors: int = 20,
              n_states: int = 10) -> Inputs:
    """Made-up inputs with the shapes of the real ones (by default 785 and 9,805 detections, 10 states, 20
    donors and 20,000 subsample cells), drawn on the stream ``sim.motifs.inputs.synthetic.<seed>``: for tests,
    never for a simulation result.  Donor shares are unequal and some donor x state groups are empty, as in the
    real design."""
    g = common.rng(f"sim.motifs.inputs.synthetic.{int(seed)}")
    det_tf = 0.01 + 0.90 * g.beta(0.9, 3.0, n_tf)
    det_target = 0.01 + 0.98 * g.beta(0.9, 3.0, n_target)
    donor_w = g.gamma(0.7, size=n_donors) + 0.02
    state_w = 0.75 ** np.arange(n_states) * g.uniform(0.8, 1.25, n_states)
    present = g.random((n_donors, n_states)) < 0.7
    present[np.arange(n_donors), g.integers(0, n_states, n_donors)] = True      # every donor has a state
    present[g.integers(0, n_donors, n_states), np.arange(n_states)] = True      # every state has a donor
    w = np.outer(donor_w, state_w) * g.lognormal(0.0, 0.5, (n_donors, n_states)) * present
    w = np.where(present, np.maximum(np.rint(1e6 * w / w.sum()), 1.0), 0.0).astype(np.int64)
    donors = tuple(sorted(f"D{i + 1}" for i in range(n_donors)))
    names = [f"state {chr(97 + i % 26)}{i // 26 or ''}, synthetic" for i in range(n_states)]
    flat = largest_remainder(w.ravel().tolist(), N_SUBSAMPLE).reshape(n_donors, n_states)
    table = pd.DataFrame({"donor": np.repeat(donors, n_states), "state": np.tile(names, n_donors),
                          "n_b": flat.ravel()})
    donors, states, counts = donor_state_counts(table)
    if counts.shape != (n_donors, n_states):
        raise ValueError(f"seed {seed}: a donor or a state has no subsample cell; take another seed")
    L_c = np.exp(g.uniform(math.log(3000.0), math.log(11000.0), len(states)))
    sigma_c = g.uniform(0.4, 1.1, len(states))
    shares = counts.sum(axis=0) / counts.sum()
    L, sigma_l = pooled_library(L_c, sigma_c, shares)
    n_hub = math.ceil(HUB_FRACTION * n_tf)
    n_ref_pairs = 20 * n_tf
    n_hub_pairs = 14 * n_tf
    return Inputs(det_tf=det_tf, det_target=det_target, states=states, L_c=L_c, sigma_c=sigma_c,
                  sigma_within=within_state_sd(sigma_c), L=L, sigma_l=sigma_l, s_hub=n_hub_pairs / n_ref_pairs,
                  donors=donors, subsample_counts=counts, state_shares=shares,
                  tf_ids=tuple(f"SYNTHTF{i:06d}" for i in range(n_tf)),
                  target_ids=tuple(f"SYNTHTG{i:06d}" for i in range(n_target)), n_hub=n_hub,
                  n_hub_pairs=n_hub_pairs, n_ref_pairs=n_ref_pairs,
                  sources=tuple((role, f"synthetic.{int(seed)}", "") for role in ROLES))
