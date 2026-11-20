from __future__ import annotations

import copy
import importlib
import pkgutil

import numpy as np
import pytest

import sagmb
from sagmb import common


def test_seeds_are_reproducible_and_distinct():
    assert common.seed_for("a") == common.seed_for("a")
    assert common.seed_for("a") != common.seed_for("b")
    assert common.seed_for("a", base=1) != common.seed_for("a")
    x = common.rng("sim.cond.S0.rep1").normal(size=5)
    y = common.rng("sim.cond.S0.rep1").normal(size=5)
    np.testing.assert_array_equal(x, y)


def test_thread_env_caps_every_pool():
    env = common.thread_env(3, base={})
    assert all(env[v] == "3" for v in common.THREAD_VARS)
    assert common.thread_env(base={})["OMP_NUM_THREADS"] == str(common.PRESPECIFIED["shared"]["threads_per_process"])


def test_fisher_z_var():
    assert common.fisher_z_var(103, "pearson") == pytest.approx(0.01)
    assert common.fisher_z_var(103, "fieller") == pytest.approx(0.0106)
    assert common.fisher_z_var(103, "bonett_wright", r=0.5) == pytest.approx(1.125 / 100)
    with pytest.raises(ValueError):
        common.fisher_z_var(3)
    assert common.fisher_z(1.0) == pytest.approx(np.arctanh(0.999))


def test_prespecified_hash_detects_changes(monkeypatch):
    h = common.prespecified_hash(("shared",))
    assert h == common.prespecified_hash(("shared",))
    mod = copy.deepcopy(common.PRESPECIFIED)
    mod["shared"]["block_cap"] = 501
    monkeypatch.setattr(common, "PRESPECIFIED", mod)
    assert common.prespecified_hash(("shared",)) != h


def _complete_f1(monkeypatch) -> dict:
    """A PRESPECIFIED copy with every F1 section filled and nothing pending."""
    mod = copy.deepcopy(common.PRESPECIFIED)
    for s in ("sim", "cond", "leadlag", "motifs", "assoc"):
        mod[s] = {"toy": s}
    mod["pending_f1"] = []
    monkeypatch.setattr(common, "PRESPECIFIED", mod)
    return mod


def _rows_for(level: str, date: str = "2026-10-26") -> list[dict]:
    from sagmb import decisions
    return [dict(id=k, date=date, status="prespecified", item=k, note="")
            for k in decisions.prespecified_key_ids(common.FREEZE_SECTIONS[level])]


def test_freeze_guard_requires_a_matching_freeze(tmp_log, monkeypatch):
    from sagmb import decisions
    with pytest.raises(common.FreezeError):
        common.freeze_guard("F1")
    pending = copy.deepcopy(common.PRESPECIFIED)            # the real list is empty once the F1 keys are written
    pending["pending_f1"] = ["sim"]
    monkeypatch.setattr(common, "PRESPECIFIED", pending)
    with pytest.raises(ValueError, match="sections still pending"):
        decisions.write_freeze("F1", "test")
    mod = _complete_f1(monkeypatch)
    with pytest.raises(ValueError, match="no prespecified row"):     # keys without a prespecified row
        decisions.write_freeze("F1", "test")
    decisions.write_module_rows("t", _rows_for("F1"))
    decisions.write_freeze("F1", "test", today="2026-10-27")
    common.freeze_guard("F1")                               # passes
    with pytest.raises(common.FreezeError):
        common.freeze_guard("F2")                           # not written
    mod["shared"]["block_cap"] = 999                        # change after the freeze
    with pytest.raises(common.FreezeError):
        common.freeze_guard("F1")
    with pytest.raises(common.FreezeError):
        common.freeze_guard("F1", post_hoc="nope")          # needs an existing post_hoc row
    decisions.write_module_rows("t2", [dict(id="ph_early", date="2026-10-26", status="post_hoc", item="x",
                                            note=""),
                                       dict(id="ph1", date="2026-10-28", status="post_hoc", item="x", note="")])
    with pytest.raises(common.FreezeError):
        common.freeze_guard("F1", post_hoc="ph_early")      # dated before the freeze
    common.freeze_guard("F1", post_hoc="ph1")
    with pytest.raises(ValueError):
        decisions.write_freeze("F1", "again")               # rewriting needs supersede=<post_hoc id>


def test_post_hoc_never_replaces_a_missing_freeze(tmp_log, monkeypatch):
    from sagmb import decisions
    decisions.write_module_rows("t", [dict(id="ph1", date="2026-10-28", status="post_hoc", item="x", note="")])
    with pytest.raises(common.FreezeError):
        common.freeze_guard("F1", post_hoc="ph1")
    monkeypatch.setenv("SAGMB_POST_HOC", "ph1")
    with pytest.raises(common.FreezeError):
        common.freeze_guard("F2", allow_env=True)


def test_f2_needs_a_matching_f1_and_application_keys(tmp_log, monkeypatch):
    from sagmb import decisions
    mod = _complete_f1(monkeypatch)
    decisions.write_module_rows("t", _rows_for("F1"))
    mod["app"] = {"toy": "app"}
    decisions.write_module_rows("u", [dict(id="pre.app.toy", date="2026-10-26", status="prespecified", item="x",
                                           note="")])
    with pytest.raises(ValueError):
        decisions.write_freeze("F2", "no F1 yet", today="2026-10-27")
    decisions.write_freeze("F1", "f1", today="2026-10-27")
    decisions.write_freeze("F2", "f2", today="2026-10-28")
    common.freeze_guard("F2")


def test_corrupt_freeze_file_fails_closed(tmp_log):
    _, ff = tmp_log
    ff.write_text("{not json")
    with pytest.raises(common.FreezeError):
        common.freeze_guard("F1")
    ff.write_text('{"F1": {"date": "2026-10-27"}}')
    with pytest.raises(common.FreezeError):
        common.freeze_guard("F1")
    ff.write_bytes('{"F1": {"hash": "f", "date": "2026-10-27"}}'.encode("utf-16"))   # not UTF-8
    with pytest.raises(common.FreezeError, match="cannot read"):
        common.read_freeze()


def test_check_free_space(tmp_path):
    assert common.check_free_space(tmp_path / "missing" / "dir", 0.0) > 0
    with pytest.raises(RuntimeError):
        common.check_free_space(tmp_path, 1e9)


def test_machine_status_fields():
    s = common.machine_status(max_load=1e9, min_free_gb=0.0)
    assert set(s) >= {"load1", "free_gb", "ok"} and s["ok"]
    assert common.machine_status(max_load=-1.0)["ok"] is False


def test_no_legacy_packages_importable():
    """The retired legacy packages (conditionality, directionality, motifs, synthesis) are gone from src/."""
    src = common.REPO / "src"
    assert sorted(p.name for p in src.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))) == ["sagmb"]
    for m in pkgutil.walk_packages(sagmb.__path__, "sagmb."):
        importlib.import_module(m.name)   # every module imports without side effects
