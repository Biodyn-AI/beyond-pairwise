"""Tests of the analysis of one replicate dataset (``sagmb.sim.cond.replicate``).

The datasets are built by hand from a tiny Poisson-lognormal draw of this file; no test simulates more than a
handful of them.

* the rows of a replicate are exactly the planned rows, inside and outside the replicate range of a method;
* each row equals a direct call of the estimator modules on the same units and jackknife allocations;
* units without a statistic give 'untestable' rows, never an exception and never a missing row, also in the run
  arm; a PB1 row without state 1 is not 'testable';
* the J = 4 reading of ``sim.cond_j_min_size`` and the L-testability of ``cond.l_scale_switch``;
* the sums of the D-var ratios of S0 on every scale of the replicate, the state means of every fit, and what a
  comparator ran on (donors, cells, draws), each counted in the test;
* the two analyses of the compositional arm differ only in the library; the run arm; the D-var block;
* the L2 statistic against the reference of ``sagmb.cond``; one draw of the generator, when it is there.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_cond_replicate.py``
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from sagmb import common
from sagmb.common import PRESPECIFIED as P
from sagmb.cond import comparators as C
from sagmb.cond import naive as N
from sagmb.cond import stage2
from sagmb.cond import stats as S
from sagmb.cond import unit as U
from sagmb.sim import store
from sagmb.sim.cond import design as D
from sagmb.sim.cond import replicate as R

CORE = ("decision", "p_value", "estimate", "se", "df")
S0 = "J=8,nbar=200,tau=0.05,rho0=0.3,pair=median"


@dataclasses.dataclass
class Unit:
    donor: int
    state: int
    block: S.Block
    run: np.ndarray | None = None
    lib_all: np.ndarray | None = None


@dataclasses.dataclass
class Dataset:
    units: list
    K: int
    info: dict = dataclasses.field(default_factory=dict)


def draw(rng, n=70, rho=0.3, sigma=1.2, zero_a=False) -> S.Block:
    """One block of the pair: Poisson counts with lognormal rates (``sigma`` 0: no latent variation)."""
    s = np.exp(np.log(4500.0) + 0.3 * rng.standard_normal(n))
    e = rng.standard_normal((2, n))
    e[1] = rho * e[0] + math.sqrt(1.0 - rho * rho) * e[1]
    y = rng.poisson(s * np.exp(np.array([[-8.6], [-8.2]]) + sigma * e)).astype(float)
    if zero_a:
        y[0] = 0.0
    return S.Block(counts=y, lib=y.sum(axis=0) + rng.poisson(s).astype(float))


def dataset(seed, J=6, K=4, n=70, donors=None, **how) -> Dataset:
    """``J`` donors per state from a pool of ``donors`` (default: every donor holds every state); ``how(d, k)``
    entries are passed to :func:`draw` (``flat``: units without latent variation, ``zero``: gene a all zero)."""
    rng = np.random.default_rng(seed)
    pool = J if donors is None else donors
    units = []
    for d in range(pool):
        for k in range(K):
            if donors is not None and (d + k) % pool >= J:
                continue
            flat, zero = (d, k) in how.get("flat", ()), (d, k) in how.get("zero", ())
            units.append(Unit(d, k, draw(rng, n, sigma=0.0 if flat else 1.2, zero_a=zero)))
    return Dataset(units, K, {"redraws": 3, "absent": 0})


def by_key(rows) -> dict:
    return {(x["method"], x["scale"], x["analysis"], x["unit"]): x for x in rows}


def direct(cell, r, data, scale="O", lib=None):
    """Unit values and the fit of one scale by direct calls: units by donor and state, allocations from ``jk``."""
    units = sorted(data.units, key=lambda u: (u.donor, u.state))
    rng = common.rng(cell.stream(r, "jk"))
    vals = []
    for u in units:
        g = U.jackknife_groups(u.block.n_cells, rng)
        lib_u = u.block.lib if lib is None else getattr(u, lib)
        vals.append(U.pair_z(u.block.counts[0], u.block.counts[1], lib_u, g)[U.KERNEL_SCALES.index(scale)])
    vals = np.array(vals)
    donor, state = np.array([u.donor for u in units]), np.array([u.state for u in units])
    ok = vals[:, U.ELIGIBLE] > 0
    counts = np.bincount(state[ok], minlength=data.K)
    rows = ok & (counts >= R.MIN_DONORS[scale])[state]
    fit = stage2.fit(vals[rows, U.Z], vals[rows, U.V], state[rows], donor[rows])
    return vals, rows, donor, state, counts, fit


def stub_memento(monkeypatch, calls=None):
    def fake(counts, state, donor, k, l, stream, **kwargs):
        if calls is not None:
            calls.append((np.array(counts), np.array(state), np.array(donor), k, l, stream, kwargs))
        if not len(counts):
            return C.Result("memento", status=C.UNTESTABLE, note="a state without cells")
        return C.Result("memento", p=0.5, reject=False, info={"size_genes": R.MEMENTO_SIZE_GENES})
    monkeypatch.setattr(R.C, "memento_test", fake)


# ----------------------------------------------------------------------------- planned rows
def test_constants_follow_the_keys():
    assert "at least 5 of its donors have an L-eligible unit" in P["cond"]["l_scale_switch"] and R.L_MIN_DONORS == 5
    assert R.BLOCK_MIN == P["shared"]["block_min_cells"] == 50 and R.ALPHA == P["shared"]["alpha"]
    assert tuple(R.DVAR_COLUMNS) == D.DVAR_ESTIMATES and R.MEMENTO_SIZE_GENES == "all"
    assert "in the J = 4 cells the df < 4 rule is not applied" in P["sim"]["cond_j_min_size"]
    assert set(R.ANALYSERS) == {"s0", "s1", "s2", "s2b", "s3", "comp", "run", "misspec", "dvar"}
    with pytest.raises(ValueError, match="no analysis for the scenario"):
        R.analyse(D.cell("s4b", "T0"), 0, Dataset([], 4))


@pytest.mark.parametrize("r", [0, 499, 500, 999, 1000, 2999])
def test_rows_of_a_replicate_are_the_planned_rows(monkeypatch, r):
    stub_memento(monkeypatch)
    cell = D.cell("s0", S0)
    rows = R.analyse(cell, r, dataset(1, J=5, donors=7))
    assert all(x["replicate"] == r for x in rows) and sum(x["method"] == R.DATASET for x in rows) == 1
    planned = {(x.method, x.scale, x.analysis) for x in cell.rows_at(r)}
    assert {(x["method"], x["scale"], x["analysis"]) for x in rows if x["method"] != R.DATASET} == planned
    assert ("M2-D", "D", "") in planned if r < 500 else ("M2-D", "D", "") not in planned
    assert (("memento", "raw", "") in planned) == (r < 500) and (("M1", "O", "") in planned) == (r < 1000)
    units = {x["unit"] for x in rows if x["method"] == "M2-O"}
    assert units == {R.UNITS, "state 1", R.OMNIBUS} and len(by_key(rows)) == len(rows)
    assert by_key(rows)[(R.DATASET, "", "", "")]["redraws"] == 3
    store.records(rows)                                             # the rows are records of the store


def test_rows_of_the_other_scenarios(monkeypatch):
    stub_memento(monkeypatch)
    data = dataset(2, J=6)
    for scenario, cell_id, r in (("s1", "factor=ii,rho0=0.6", 0), ("s1", "factor=ii,rho0=0.6", 1500),
                                 ("s2", "Delta_mix=2.0", 0), ("s2b", "Delta_sub=0.5,rho0=0,s_pi=0.5", 0),
                                 ("s3", "arm=half,delta_1=0.3,J=8,nbar=200,tau=0.05", 0),
                                 ("misspec", "arm=gamma,J=8,rho0=0.3", 0)):
        cell = D.cell(scenario, cell_id)
        rows = [x for x in R.analyse(cell, r, data) if x["method"] != R.DATASET]
        assert {(x["method"], x["scale"]) for x in rows} == {(x.method, x.scale) for x in cell.rows_at(r)}
        states = {x["unit"] for x in rows if x["method"] in ("M2-O", "M2-L", "M0", "M0b")} - {R.UNITS, R.OMNIBUS}
        assert states == ({"state 1", "state 2"} if scenario == "s2" else {"state 1"})
        assert all(("e5a_s" in x) == (scenario == "s2") for x in rows if x["method"] == "M0")
        units = [x for x in rows if x["unit"] == R.UNITS]
        assert units and all("mu_1" in x and "sum_z" not in x for x in units)      # the D-var sums are those of S0


# ----------------------------------------------------------------------------- direct calls
def test_rows_equal_direct_calls_of_the_estimator_modules(monkeypatch):
    stub_memento(monkeypatch)
    cell, r = D.cell("s0", S0), 7
    data = dataset(3, J=5, donors=7)
    ordered = sorted(data.units, key=lambda u: (u.donor, u.state))
    rows = by_key(R.analyse(cell, r, data))
    for scale in ("O", "D", "L"):
        vals, used, donor, state, counts, fit = direct(cell, r, data, scale)
        c, o = stage2.contrast(fit, 0), stage2.omnibus(fit)
        got = rows[(f"M2-{scale}", scale, "", "state 1")]
        want = {"estimate": c.delta, "se": c.se, "df": c.df, "p_value": c.p, "lo": c.lo, "hi": c.hi,
                "p_treat": c.p_treat, "mu": fit.mu[0], "decision": int(c.p < 0.05), "testable": int(c.testable)}
        assert {k: got[k] for k in want} == pytest.approx(want, abs=1e-12)
        assert got["status"] == (store.DECIDED if c.testable else store.UNTESTABLE)
        got = rows[(f"M2-{scale}", scale, "", R.OMNIBUS)]
        assert (got["p_value"], got["df"], got["decision"]) == pytest.approx((o.p, o.df2, int(o.p < 0.05)), abs=1e-12)
        got = rows[(f"M2-{scale}", scale, "", R.UNITS)]
        assert got["tau2"] == pytest.approx(fit.tau2, abs=1e-14) and got["n_rows"] == used.sum() == fit.n_rows
        assert [got[f"donors_{k + 1}"] for k in range(4)] == counts.tolist() and got["n_units"] == len(data.units)
        assert [got[f"mu_{k + 1}"] for k in range(4)] == pytest.approx(fit.mu.tolist(), abs=1e-14)    # every state
        # sim.cond_s0 and cond.diagnostics: the D-var ratios of S0 'by detection, n, rho and scale', so the sums
        # of z, z^2 and of each variance estimate over the units that enter the scale, on every scale; the
        # analytic estimates are written out here: 1 / (n - 3), 1.06 / (n - 3), (1 + r^2 / 2) / (n - 3)
        ok = vals[:, U.ELIGIBLE] > 0
        zs, ns = vals[ok, U.Z], np.array([u.block.n_cells for u in ordered])[ok]
        want = {"sum_z": zs.sum(), "sum_z2": (zs ** 2).sum(), "sum_v_jackknife": vals[ok, U.V].sum(),
                "sum_v_jackknife_raw": vals[ok, U.V_RAW].sum(), "sum_v_inv_n3": (1.0 / (ns - 3)).sum(),
                "sum_v_fieller": (1.06 / (ns - 3)).sum(),
                "sum_v_bonett_wright": ((1.0 + np.tanh(zs) ** 2 / 2.0) / (ns - 3)).sum()}
        assert set(want) == set(R.SUM_COLUMNS) and got["n_eligible"] == ok.sum() == 20
        assert {k: got[k] for k in want} == pytest.approx(want, rel=1e-12), scale
    # scale O: the comparators on the same donor-state values
    vals, used, donor, state, counts, fit = direct(cell, r, data, "O")
    z, v = vals[used, U.Z], vals[used, U.V]
    results = {"PB1": (C.pb1(z, state[used], donor[used], 0), "state 1"),
               "HKSJ": (C.hksj(z, v, state[used], donor[used], 0, 1), R.PAIR),
               "M3": (C.m3(z, v, state[used], donor[used], 0, 1, common.rng(cell.stream(r, "m3"))), R.PAIR),
               "CWB": (C.cwb(fit, common.rng(cell.stream(r, "cwb"))), R.OMNIBUS)}
    units = sorted(data.units, key=lambda u: (u.donor, u.state))
    two = [u for u in units if u.state in (0, 1)]
    cat = {g: np.concatenate([u.block.counts[g] for u in two]) for g in (0, 1)}
    results["M1"] = (C.m1(cat[0], cat[1], np.concatenate([u.block.lib for u in two]),
                          np.repeat([u.state for u in two], [u.block.n_cells for u in two]), 0, 1,
                          common.rng(cell.stream(r, "m1"))), R.PAIR)
    for method, (res, unit) in results.items():
        got = rows[(method, "O", "", unit)]
        assert got["status"] == res.status == store.DECIDED and got["decision"] == int(res.reject), method
        assert got["p_value"] == pytest.approx(res.p, abs=1e-12), method
        for k in ("estimate", "se", "df"):
            assert got[k] == pytest.approx(getattr(res, k), abs=1e-12, nan_ok=True), (method, k)
        assert "note" not in got, method
    # what each comparator ran on, counted here from the units: the donors of the fit (PB1, CWB), the donors with
    # both states (HKSJ, M3), the pooled cells of the two states (M1); and the draws that sim.cond_methods gives
    in_state = {s: {u.donor for u in ordered if u.state == s} for s in range(4)}
    both = len(in_state[0] & in_state[1])
    used_by = {m: rows[(m, "O", "", u)]["n_used"] for m, (_, u) in results.items()}
    assert used_by == {"PB1": 7, "CWB": 7, "HKSJ": both, "M3": both, "M1": sum(u.block.n_cells for u in two)}
    assert len(set.union(*in_state.values())) == 7 and 2 <= both < 5
    draws = {m: rows[(m, "O", "", u)]["n_draws"] for m, (_, u) in results.items()}
    assert (draws["PB1"], draws["HKSJ"], draws["M1"], draws["M3"]) == (0, 0, 199, 2 ** both)    # M3: exact
    cwb, m1 = rows[("CWB", "O", "", R.OMNIBUS)], rows[("M1", "O", "", R.PAIR)]
    assert 20 <= draws["CWB"] <= 399 and cwb["n_exceed"] <= 20              # Besag-Clifford: h = 20, B_max = 399
    assert cwb["p_value"] == pytest.approx(20 / draws["CWB"] if cwb["n_exceed"] == 20 else (1 + cwb["n_exceed"]) / 400)
    assert m1["p_value"] == pytest.approx((1 + m1["n_exceed"]) / 200)
    assert rows[("M3", "O", "", R.PAIR)]["p_value"] == pytest.approx(rows[("M3", "O", "", R.PAIR)]["n_exceed"]
                                                                     / 2 ** both)
    # the naive tests on the pooled cells of the four states
    cells = [N.Cells(*(np.concatenate([getattr(u.block, a)[g] if g is not None else u.block.lib
                                       for u in units if u.state == k]) for a, g in (("counts", 0), ("counts", 1),
                                                                                    ("lib", None))),
                     donor=np.concatenate([np.full(u.block.n_cells, u.donor) for u in units if u.state == k]))
             for k in range(4)]
    pools = N.pool_statistics(cells)
    for method, test in (("M0", N.m0(pools)), ("M0b", N.m0b(pools))):
        got = rows[(method, "O", "", "state 1")]
        assert (got["estimate"], got["se"], got["p_value"]) == pytest.approx(
            (test.estimate[0], test.se[0], test.p[0]), abs=1e-12) and got["decision"] == int(test.reject[0])
    designs = [N.Design(n=[u.block.n_cells for u in units if u.state == k],
                        donor=[u.donor for u in units if u.state == k]) for k in range(4)]
    got = rows[("M0b", "O", "", "state 1")]
    for f, tau2, tau2_b in ((1.0, 0.01, 0.004), (1.06, 0.0025, 0.0)):
        v_true = f * got["sf_within"] + (tau2 - tau2_b) * got["sf_donor"] + tau2_b * got["sf_shared"]
        assert N.predicted_size(got["sf_within"], v_true) == pytest.approx(
            N.m0b_size(designs, 0, tau2_donor=tau2, tau2_b=tau2_b, f=f), abs=1e-13)
    assert got["sf_run"] == pytest.approx(got["sf_donor"])         # one run per unit, one unit per donor and state


def test_the_pooled_statistics_of_a_replicate_are_computed_once(monkeypatch):
    stub_memento(monkeypatch)
    calls, real = [], N.pool_statistics
    monkeypatch.setattr(R.N, "pool_statistics", lambda cells, *a, **k: calls.append(len(cells)) or real(cells, *a, **k))
    cell, data = D.cell("s0", S0), dataset(3, J=5, donors=7)
    assert {"M0", "M0b"} <= {x.method for x in cell.rows_at(0)}
    rows = by_key(R.analyse(cell, 0, data))
    assert calls == [4]                                          # M0 and M0b read the pools of the four states
    pooled = R.pooled_states(R.Units(cell, 0, data))
    for method, test in (("M0", N.m0), ("M0b", N.m0b)):          # and each row is its own test of them
        want, got = test(real(pooled[1])), rows[(method, "O", "", "state 1")]
        assert (got["estimate"], got["se"], got["p_value"]) == (want.estimate[0], want.se[0], want.p[0])
    alone = R.naive_records({"method": "M0b"}, pooled)           # a caller without the pools: computed for it
    assert alone[0]["p_value"] == rows[("M0b", "O", "", "state 1")]["p_value"] and calls == [4, 4]


def test_memento_is_called_with_its_default_and_the_option_is_recorded(monkeypatch):
    calls: list = []
    stub_memento(monkeypatch, calls)
    cell, data = D.cell("s0", S0), dataset(4, J=5)
    row = by_key(R.analyse(cell, 3, data))[("memento", "raw", "", R.PAIR)]
    (counts, state, donor, k, l, stream, kwargs), = calls
    assert (k, l, stream, kwargs) == (0, 1, cell.stream(3, "memento"), {}) and row["size_genes"] == "all"
    two = [u for u in data.units if u.state in (0, 1)]
    assert counts.shape == (sum(u.block.n_cells for u in two), 3) and set(state) == {0, 1}
    first = two[0].block
    assert np.array_equal(counts[:first.n_cells].T, [first.counts[0], first.counts[1],
                                                     first.lib - first.counts.sum(axis=0)])
    assert row["status"] == store.DECIDED and row["decision"] == 0 and row["p_value"] == 0.5


# ----------------------------------------------------------------------------- untestable rows
def test_units_without_a_statistic_give_untestable_rows(monkeypatch):
    stub_memento(monkeypatch)
    cell = D.cell("s0", S0)
    full = {(x["method"], x["scale"], x["unit"]) for x in R.analyse(cell, 0, dataset(5, J=8))}
    # gene a is not detected in any unit of state 1: the state has no row
    lost = by_key(R.analyse(cell, 0, dataset(5, J=8, zero={(d, 0) for d in range(8)})))
    assert {(m, s, u) for m, s, _, u in lost} == full
    for method in ("M2-O", "M2-D", "M2-L", "M0", "M0b", "PB1"):
        row = lost[(method, method[-1] if method.startswith("M2") else "O", "", "state 1")]
        assert row["status"] == store.UNTESTABLE and "decision" not in row
        assert row.get("testable", 0) == 0                      # no row without state 1 says 'testable'
    assert lost[("PB1", "O", "", "state 1")]["testable"] == lost[("M2-O", "O", "", "state 1")]["testable"] == 0
    assert "mu_1" not in lost[("M2-O", "O", "", R.UNITS)] and "mu_2" in lost[("M2-O", "O", "", R.UNITS)]
    # the record keeps why a comparator has no test, and on how many donors with both states it stood
    assert lost[("HKSJ", "O", "", R.PAIR)]["note"] == "fewer than two donors with both states"
    assert lost[("M3", "O", "", R.PAIR)]["note"] == "no donor with both states"
    assert lost[("HKSJ", "O", "", R.PAIR)]["n_used"] == lost[("M3", "O", "", R.PAIR)]["n_used"] == 0
    assert lost[("M2-O", "O", "", R.UNITS)]["donors_1"] == 0 and lost[("M2-O", "O", "", R.UNITS)]["n_states"] == 3
    assert lost[("M2-O", "O", "", R.OMNIBUS)]["status"] == store.DECIDED       # the omnibus of states 2 to 4
    assert lost[("HKSJ", "O", "", R.PAIR)]["status"] == lost[("M3", "O", "", R.PAIR)]["status"] == store.UNTESTABLE
    assert lost[("M1", "O", "", R.PAIR)]["status"] == store.UNTESTABLE
    # blocks below 50 cells, and a dataset without a unit: every row is there and none is decided
    for data in (dataset(6, J=5, n=40), Dataset([], 4)):
        rows = R.analyse(cell, 0, data)
        assert {(x["method"], x["scale"], x["unit"]) for x in rows} == full
        assert all(x["status"] == store.UNTESTABLE for x in rows if x["unit"] not in ("", R.UNITS))
    with pytest.raises(ValueError, match="two units in one state"):
        R.analyse(cell, 0, Dataset(dataset(5, J=5).units[:1] * 2, 4))


def test_pb1_is_testable_only_when_state_1_is_in_its_fit(monkeypatch):
    """``cond.stage2``: a contrast with fewer than 4 degrees of freedom is not testable; a state that is not in
    the fit has no contrast, so its PB1 row is 'untestable' with ``testable`` 0, as its M2 row is."""
    stub_memento(monkeypatch)
    cell = D.cell("s0", S0)
    data = dataset(5, J=6)
    data.units = [u for u in data.units if not (u.state == 0 and u.donor > 0)]      # state 1 has one donor
    rows = by_key(R.analyse(cell, 0, data))
    pb1, m2 = rows[("PB1", "O", "", "state 1")], rows[("M2-O", "O", "", "state 1")]
    assert rows[("M2-O", "O", "", R.UNITS)]["donors_1"] == 1 and rows[("M2-O", "O", "", R.UNITS)]["n_states"] == 3
    assert (pb1["status"], pb1["testable"]) == (m2["status"], m2["testable"]) == (store.UNTESTABLE, 0)
    assert "decision" not in pb1 and pb1["n_used"] == 6 and "without a row" in pb1["note"]
    # with state 1 in the fit the flag is the floor itself: df >= 4
    full = by_key(R.analyse(cell, 0, dataset(5, J=6)))[("PB1", "O", "", "state 1")]
    assert full["df"] >= 4 and full["testable"] == 1 and full["status"] == store.DECIDED
    # fewer than two states with two donors: no fit, and neither row is testable
    alone = by_key(R.analyse(cell, 0, Dataset([u for u in dataset(5, J=6).units if u.state == 1], 4)))
    assert alone[("PB1", "O", "", "state 1")] == {"method": "PB1", "scale": "O", "analysis": "", "unit": "state 1",
                                                 "status": store.UNTESTABLE, "testable": 0, "replicate": 0}
    # a comparator that fails keeps its message next to the kind of the failure
    monkeypatch.setattr(R.C, "memento_test", lambda *a, **k: C.Result("memento", status="failed: ValueError",
                                                                      note="bad input"))
    failed = by_key(R.analyse(cell, 0, dataset(5, J=6)))[("memento", "raw", "", R.PAIR)]
    assert (failed["status"], failed["note"], failed["n_draws"]) == ("failed: ValueError", "bad input", 0)
    assert "decision" not in failed
    store.records([failed, full, pb1])                           # a text column next to rows without it


def test_the_j4_rung_is_read_without_the_df_floor():
    rule = D.cell("s0", "J=4,nbar=200,tau=0.05,rho0=0.3,pair=median")
    assert rule.row("M2-O").has_role(D.J_MIN, "rung")
    plain = dataclasses.replace(rule, rows=tuple(dataclasses.replace(x, roles=()) for x in rule.rows))
    data = dataset(7, J=4, donors=6)
    free, floor = by_key(R.analyse(rule, 0, data)), by_key(R.analyse(plain, 0, data))
    key = ("M2-O", "O", "", "state 1")
    assert free[key]["df"] < 4 and free[key]["testable"] == 0
    assert free[key]["status"] == store.DECIDED and floor[key]["status"] == store.UNTESTABLE
    assert {k: v for k, v in free[key].items() if k != "status"} == {k: v for k, v in floor[key].items()
                                                                     if k != "status"}
    assert math.isfinite(floor[key]["p_value"]) and floor[key]["decision"] in (0, 1)     # kept below the floor
    # the floor stays for every other row of the rule cell: the omnibus, scale D, PB1
    assert free[("M2-O", "O", "", R.OMNIBUS)]["status"] == store.UNTESTABLE
    assert free[("M2-D", "D", "", "state 1")]["status"] == store.UNTESTABLE
    assert free[("PB1", "O", "", "state 1")]["status"] == store.UNTESTABLE
    assert free[("PB1", "O", "", "state 1")]["testable"] == 0
    # a check cell (J = 5) applies the floor: untestable exactly when df < 4
    check = D.cell("s0", "J=5,nbar=200,tau=0.05,rho0=0.3,pair=median")
    row = by_key(R.analyse(check, 0, dataset(8, J=5, donors=8)))[key]
    assert (row["status"] == store.UNTESTABLE) == (row["df"] < 4) == (row["testable"] == 0)


@pytest.mark.parametrize("flat, eligible", [(2, False), (1, True)])
def test_scale_l_testability_at_five_donors(flat, eligible):
    cell, r = D.cell("s0", "J=8,nbar=200,tau=0.05,rho0=0.3,pair=median"), 0
    data = dataset(11, J=6, n=150, flat={(d, 0) for d in range(flat)})
    vals, used, donor, state, counts, _ = direct(cell, r, data, "L")
    assert counts.tolist() == [6 - flat, 6, 6, 6]              # a unit without latent variation is not L-eligible
    rows = by_key(R.analyse(cell, r, data))
    units, first = rows[("M2-L", "L", "", R.UNITS)], rows[("M2-L", "L", "", "state 1")]
    assert [units[f"donors_{k + 1}"] for k in range(4)] == counts.tolist()
    assert units["n_eligible"] == 24 - flat and units["n_states"] == (4 if eligible else 3)
    ok = (vals[:, U.ELIGIBLE] > 0) & ((state != 0) | eligible)
    fit = stage2.fit(vals[ok, U.Z], vals[ok, U.V], state[ok], donor[ok])
    assert units["n_rows"] == ok.sum() and units["tau2"] == pytest.approx(fit.tau2, abs=1e-14)
    assert rows[("M2-L", "L", "", R.OMNIBUS)]["p_value"] == pytest.approx(stage2.omnibus(fit).p, abs=1e-12)
    if eligible:
        c = stage2.contrast(fit, 0)                             # state 1 against the mean of states 2 to 4
        assert (first["estimate"], first["df"]) == pytest.approx((c.delta, c.df), abs=1e-12)
        assert first["status"] == (store.DECIDED if c.df >= 4 else store.UNTESTABLE)
    else:
        assert first == {"method": "M2-L", "scale": "L", "analysis": "", "unit": "state 1", "replicate": 0,
                         "status": store.UNTESTABLE, "testable": 0}
    assert rows[("M2-O", "O", "", "state 1")]["status"] == store.DECIDED      # scale O keeps all six donors


# ----------------------------------------------------------------------------- arms
def test_the_two_analyses_of_the_compositional_arm_differ_only_in_the_library():
    cell, data = D.cell("comp", "rho0=0.3"), dataset(12, J=6)
    rng = np.random.default_rng(0)
    for u in data.units:
        u.lib_all = u.block.lib / (1.0 - rng.beta(4.0, 5.0, u.block.n_cells))
    rows = R.analyse(cell, 0, data)
    planned = {(x.method, x.scale, x.analysis) for x in cell.rows}
    assert {(x["method"], x["scale"], x["analysis"]) for x in rows if x["method"] != R.DATASET} == planned
    both = by_key(rows)
    swapped = Dataset([Unit(u.donor, u.state, S.Block(counts=u.block.counts, lib=u.lib_all), lib_all=u.block.lib)
                       for u in data.units], 4)
    other = by_key(R.analyse(cell, 0, swapped))                 # lib_all in the place of lib_nondom
    n = 0
    for (method, scale, analysis, unit), row in both.items():
        if analysis == "lib_all":
            twin = other[(method, scale, "lib_nondom", unit)]
            assert {k: v for k, v in row.items() if k != "analysis"} == pytest.approx(
                {k: v for k, v in twin.items() if k != "analysis"}, abs=0, nan_ok=True)
            n += 1
    assert n == 10 and both[("M2-O", "O", "lib_all", "state 1")] != both[("M2-O", "O", "lib_nondom", "state 1")]
    vals, used, donor, state, _, fit = direct(cell, 0, data, "O", lib="lib_all")     # the same allocations
    assert both[("M2-O", "O", "lib_all", "state 1")]["estimate"] == pytest.approx(stage2.contrast(fit, 0).delta)
    with pytest.raises(ValueError, match="lib_all of every unit"):
        R.analyse(cell, 0, dataset(12, J=6))


def test_run_arm_rows():
    cell, data = D.cell("run", "J=8,nbar=200,tau_run=0.02"), dataset(13, J=5, n=130)
    for i, u in enumerate(data.units):
        u.run = (np.arange(u.block.n_cells) >= (40 if i == 0 else 75)).astype(np.int8)     # unit 0: a run of 40
    rows = R.analyse(cell, 0, data)
    split = [x for x in rows if x["method"] == D.RUN_SPLIT]
    assert len(split) == len(data.units) == len({x["unit"] for x in split})
    units = sorted(data.units, key=lambda u: (u.donor, u.state))
    cat = [np.concatenate([f(u) for u in units]) for f in (lambda u: u.block.counts[0], lambda u: u.block.counts[1],
                                                           lambda u: u.block.lib, lambda u: u.run)]
    want = N.run_split(N.Cells(cat[0], cat[1], cat[2], unit=np.repeat(np.arange(20), 130)), cat[3])
    assert [x["status"] for x in split] == [store.UNTESTABLE] + [store.DECIDED] * 19 and want.m == 19
    assert sum(x.get("decision", 0) for x in split) == want.x
    assert [x.get("p_value", math.nan) for x in split] == pytest.approx(want.test.p.tolist(), nan_ok=True)
    assert [[x["n_run0"], x["n_run1"]] for x in split] == want.n.tolist() and split[0]["unit"] == "donor 0 state 1"
    # M0b: the design of the formula holds the runs
    got = by_key(rows)[("M0b", "O", "", "state 1")]
    designs = [N.Design.from_cells(np.concatenate([np.full(130, u.donor) for u in units if u.state == k]),
                                   run=np.concatenate([u.run + 2 * i for i, u in enumerate(units) if u.state == k]))
               for k in range(4)]
    v_true = 1.06 * got["sf_within"] + 0.02 ** 2 * got["sf_run"] + 0.0016 * got["sf_donor"] + 0.0009 * got["sf_shared"]
    assert N.predicted_size(got["sf_within"], v_true) == pytest.approx(
        N.m0b_size(designs, 0, tau2_run=0.02 ** 2, tau2_donor=0.0025, tau2_b=0.0009), abs=1e-13)
    assert got["sf_run"] < got["sf_donor"]                      # two runs per donor: smaller squared shares


def test_run_arm_replicates_without_a_tested_unit_give_rows():
    """``sim.run_rules`` (ii): one row per replicate, method and test unit, with the status 'decided',
    'untestable' or the failure reason.  A run-arm replicate in which no unit passes the block rules gives its
    dataset row and 'untestable' rows, not an exception."""
    cell = D.cell("run", "J=8,nbar=200,tau_run=0.02")
    planned = {(x.method, x.scale) for x in cell.rows_at(0)}
    assert (D.RUN_SPLIT, "O") in planned
    rows = R.analyse(cell, 0, Dataset([], 4))                   # no unit: no test unit of the run split either
    assert [x["method"] for x in rows].count(R.DATASET) == 1 and rows[0]["n_units"] == 0
    assert {(x["method"], x["scale"]) for x in rows[1:]} == planned - {(D.RUN_SPLIT, "O")}
    assert all(x["status"] == store.UNTESTABLE for x in rows if x["unit"] not in ("", R.UNITS))
    small = dataset(21, J=5, n=40)                              # every unit below 50 cells
    for u in small.units:
        u.run = (np.arange(40) >= 25).astype(np.int8)
    rows = R.analyse(cell, 0, small)
    assert {(x["method"], x["scale"]) for x in rows[1:]} == planned
    split = [x for x in rows if x["method"] == D.RUN_SPLIT]
    assert [x["unit"] for x in split] == [f"donor {d} state {k}" for d in range(5) for k in range(1, 5)]
    assert all((x["status"], x["n_run0"], x["n_run1"]) == (store.UNTESTABLE, 25, 15) for x in split)
    assert all(x["status"] == store.UNTESTABLE for x in rows if x["unit"] not in ("", R.UNITS))
    # a unit below 50 cells, one with an empty second run and one with a run of two cells, among units that are
    # tested: the three give 'untestable' rows and the test of every other unit is that of these units alone
    mixed = dataset(13, J=5, n=130)
    mixed.units[2].block = draw(np.random.default_rng(2), n=40)
    for i, u in enumerate(mixed.units):
        n = u.block.n_cells
        u.run = (np.arange(n) >= (n if i == 3 else 2 if i == 4 else n // 2)).astype(np.int8)
    split = [x for x in R.analyse(cell, 0, mixed) if x["method"] == D.RUN_SPLIT]
    assert len(split) == 20 and [i for i, x in enumerate(split) if x["status"] != store.DECIDED] == [2, 3, 4]
    assert [(x["n_run0"], x["n_run1"]) for x in split[2:5]] == [(20, 20), (130, 0), (2, 128)]
    rest = [u for i, u in enumerate(mixed.units) if i not in (2, 3, 4)]
    want = N.run_split(N.Cells(*(np.concatenate([f(u) for u in rest]) for f in (
        lambda u: u.block.counts[0], lambda u: u.block.counts[1], lambda u: u.block.lib)),
        unit=np.repeat(np.arange(17), 130)), np.concatenate([u.run for u in rest]))
    tested = [x for i, x in enumerate(split) if i not in (2, 3, 4)]
    assert want.m == 17 and [x["p_value"] for x in tested] == pytest.approx(want.test.p.tolist(), abs=1e-14)
    assert [x["decision"] for x in tested] == want.test.reject.astype(int).tolist()
    with pytest.raises(ValueError, match="10X run of every cell"):
        R.analyse(cell, 0, dataset(13, J=5, n=130))             # units without runs are not a run-arm dataset


def test_dvar_block():
    cell = D.cell("dvar", "n=100,pair=median,rho=0.3")
    block = draw(np.random.default_rng(14), n=100)
    rows = by_key(R.analyse(cell, 5, Dataset([Unit(0, 0, block)], 1, {"redraws": 2})))
    assert set(rows) == {(R.DATASET, "", "", "")} | {(D.DVAR, s, "", R.BLOCK) for s in "ODL"}
    groups = U.jackknife_groups(100, common.rng(cell.stream(5, "jk")))
    want = U.pair_z(block.counts[0], block.counts[1], block.lib, groups)
    for i, scale in enumerate("ODL"):
        got, other = rows[(D.DVAR, scale, "", R.BLOCK)], U.other_variances(np.tanh(want[i, U.Z]), 100)
        assert (got["estimate"], got["v_jackknife"], got["v_jackknife_raw"]) == tuple(want[i, [U.Z, U.V, U.V_RAW]])
        assert (got["v_inv_n3"], got["v_fieller"]) == (1 / 97, 1.06 / 97) and got["status"] == store.DECIDED
        assert got["v_bonett_wright"] == other["bonett_wright"] and got["se"] == math.sqrt(want[i, U.V])
    lost = R.analyse(cell, 5, Dataset([Unit(0, 0, draw(np.random.default_rng(1), n=100, zero_a=True))], 1))
    assert [x["status"] for x in lost if x["method"] == D.DVAR] == [store.UNTESTABLE] * 3
    assert R.analyse(cell, 2000, Dataset([Unit(0, 0, block)], 1))[0]["method"] == R.DATASET      # no row at r >= R
    with pytest.raises(ValueError, match="one block"):
        R.analyse(cell, 0, Dataset([Unit(0, 0, block), Unit(1, 0, block)], 1))


# ----------------------------------------------------------------------------- scale L2, store, generator
def test_l2_statistic_equals_the_reference():
    rng = np.random.default_rng(15)
    blocks = [draw(rng, n=n, sigma=s) for n, s in ((60, 1.2), (150, 1.2), (400, 0.8), (90, 0.0), (55, 2.0))]
    sparse = draw(rng, n=60)
    sparse.counts[1, 7:] = 0.0                                  # seven cells with a count: reduced samples differ
    eligible = []
    for block in blocks + [sparse, draw(rng, n=60, zero_a=True)]:
        groups = U.jackknife_groups(block.n_cells, rng)
        ref = U.block_z(block, [[0, 1]], ("L2",), groups, compiled=False)["L2"]
        got = R.l2_row(block.counts[0], block.counts[1], block.lib, groups)
        want = [float(x[0]) for x in (ref.z, ref.v, ref.v_raw, ref.eligible, ref.flagged, ref.n_defined)]
        assert got == pytest.approx(want, abs=1e-10, nan_ok=True)
        eligible.append(bool(got[U.ELIGIBLE]))
    assert eligible[:3] == [True, True, True] and not eligible[-1]
    cell, data = D.cell("s1", "factor=baseline,rho0=0.3"), dataset(16, J=6)
    units = sorted(data.units, key=lambda u: (u.donor, u.state))
    jk = common.rng(cell.stream(1200, "jk"))
    vals = np.array([R.l2_row(u.block.counts[0], u.block.counts[1], u.block.lib,
                              U.jackknife_groups(u.block.n_cells, jk)) for u in units])
    ok = vals[:, U.ELIGIBLE] > 0
    fit = stage2.fit(vals[ok, U.Z], vals[ok, U.V], np.array([u.state for u in units])[ok],
                     np.array([u.donor for u in units])[ok])
    rows = by_key(R.analyse(cell, 1200, data))                  # replicate 1,200: scales L and L2 only
    assert {m for m, *_ in rows} == {R.DATASET, "M2-L", "M2-L2"} and ok.sum() == 24
    assert rows[("M2-L2", "L2", "", "state 1")]["estimate"] == pytest.approx(stage2.contrast(fit, 0).delta, abs=1e-12)


def test_rows_pass_through_the_store(tmp_path, monkeypatch):
    stub_memento(monkeypatch)
    cell = D.cell("s2", "Delta_mix=0.5")
    st = store.Store(tmp_path, cell.stem)
    assert store.run(st, 3, lambda r: R.analyse(cell, r, dataset(20 + r, J=5)), batch=2) == 3
    rec = st.read()
    assert st.done() == {0, 1, 2} and set(rec["replicate"]) == {0, 1, 2}
    first = rec[rec["replicate"] == 0]
    assert sorted(first["method"].unique()) == sorted({x.method for x in cell.rows} | {R.DATASET})
    m0 = first[(first["method"] == "M0") & (first["unit"] == "state 2")].iloc[0]
    assert m0["e5a_pooled"] == pytest.approx(m0["e5a_w"] + m0["e5a_d"] + m0["e5a_s"], abs=1e-12)
    assert rec["decision"].dropna().isin([0, 1]).all() and (rec["status"] != "").all()


def test_one_draw_of_the_generator_is_analysed(monkeypatch):
    G = pytest.importorskip("sagmb.sim.cond.generator")
    stub_memento(monkeypatch)
    cell = D.cell("s0", "J=5,nbar=50,tau=0.05,rho0=0.3,pair=median")
    params = G.Params(scenario="s0", J=5, nbar=50.0, m=np.tile([-9.6, -9.0], (4, 1)), sigma=np.ones((4, 2)),
                      rho=np.full(4, 0.3), S=np.full(4, 4545.5), sd_lib=np.full(4, 0.35), sd_eta=0.25, tau_lat=0.3)
    data = G.draw(cell, 0, params)
    rows = R.analyse(cell, 0, data)
    assert {(x["method"], x["scale"]) for x in rows if x["method"] != R.DATASET} == \
        {(x.method, x.scale) for x in cell.rows_at(0)}
    by = by_key(rows)
    assert by[(R.DATASET, "", "", "")]["redraws"] == data.info["redraws"]
    assert by[(R.DATASET, "", "", "")]["n_units"] == len(data.units) == by[("M2-O", "O", "", R.UNITS)]["n_units"]
    assert by[("M2-O", "O", "", R.UNITS)]["n_eligible"] == len(data.units)        # every unit passed the detection
    assert by[("M2-O", "O", "", "state 1")]["status"] in (store.DECIDED, store.UNTESTABLE)
