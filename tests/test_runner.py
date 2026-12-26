import json

import numpy as np
import pandas as pd
import pytest

from radiomap_drift import runner
from radiomap_drift.radiomap import ScanTable, Task, place_names
from radiomap_drift.scenarios import unroll


@pytest.fixture
def task(one_floor):
    parts = {f"{r}_dbm": one_floor[f"{r}_dbm"] for r in ("map", "pool", "test")}
    return Task(
        "made up",
        "a to b",
        one_floor["map_xy"],
        no_shift_dbm=one_floor["map_dbm"],
        source="a",
        **parts,
    )


def test_a_silent_scan_goes_to_the_centre_of_the_map(task):
    task.test_dbm = task.test_dbm.copy()
    task.test_dbm[4] = np.nan
    methods = runner.methods_of({"methods": {"knn": {}, "ot_knn": {}, "strongest_ap": {}}})
    for positions in runner.place_all(runner.Workbench(task), methods).values():
        np.testing.assert_allclose(positions[4], task.map_xy.mean(axis=0))


def test_each_scaling_has_its_own_k_and_coral_takes_that_of_knn(task):
    bench = runner.Workbench(task)
    methods = runner.methods_of({"methods": {"coral_knn": {}, "heq_knn": {}}})
    runner.place_all(bench, methods)
    assert {"k_raw", "k_heq"} <= set(bench.facts) and "k_zscore" not in bench.facts


def test_settings_in_a_scenario_reach_the_method(task):
    entry = {"strong": {"use": "ot_knn", "strength": 1.0}, "ot_knn": {}}
    found = runner.place_all(runner.Workbench(task), runner.methods_of({"methods": entry}))
    assert np.abs(found["strong"] - found["ot_knn"]).max() > 0


def test_an_unknown_method_is_named():
    with pytest.raises(ValueError, match="no method magic"):
        runner.methods_of({"methods": {"a": {"use": "magic"}}})


def test_positions_that_are_not_finite_stop_the_run(task):
    def broken(bench, on):
        return np.full((len(bench.heard(on)), 2), np.nan)

    from functools import partial

    with pytest.raises(FloatingPointError, match="a to b"):
        runner.place_all(runner.Workbench(task), {"broken": partial(broken, on="test")})


def test_tasks_with_one_map_share_its_networks(task, monkeypatch):
    backbone = pytest.importorskip("radiomap_drift.networks.backbone")
    trained = []
    monkeypatch.setattr(backbone, "choose_training", lambda *a: {"epochs": 1, "weight_decay": 0.0})
    monkeypatch.setattr(backbone, "train", lambda *a, seed, **k: trained.append(seed) or seed)
    networks = runner.Networks(seeds=(0, 1))
    first, second = runner.Workbench(task, networks), runner.Workbench(task, networks)
    assert first.mlps() == second.mlps() == [0, 1] and trained == [0, 1]
    assert first.facts["training"]["raw"]["epochs"] == 1
    task.source = "another map"
    first.mlps()
    assert trained == [0, 1, 0, 1]


SCENARIO = {
    "shifts": {
        "phones": {
            "survey": "made_up",
            "for_each": {"used": ["Q", "R"]},
            "name": "P to {used}",
            "map": {"phone": "P"},
            "pool": {"phone": "$used"},
            "test": {"phone": "$used"},
            "skip_methods": ["zscore_knn"],
        }
    },
    "methods": {"knn": {}, "zscore_knn": {}},
}


@pytest.fixture
def library(one_floor):
    class OneSurvey:
        def open(self, survey, only=None):
            phones = np.repeat(
                ["P", "Q", "R"], [len(one_floor["map_xy"])] + [len(one_floor["test_xy"])] * 2
            )
            xy = np.vstack([one_floor["map_xy"], one_floor["test_xy"], one_floor["test_xy"]])
            dbm = np.vstack([one_floor["map_dbm"], one_floor["test_dbm"], one_floor["pool_dbm"]])
            return ScanTable(xy, dbm, pd.DataFrame({"phone": phones, "place": place_names(xy)}))

    return OneSurvey()


def test_a_second_run_only_does_what_is_missing(tmp_path, library, monkeypatch):
    monkeypatch.setattr(unroll, "scenario", lambda name: SCENARIO)
    said = []
    runner.run("s", library, tmp_path, say=said.append)
    assert len(said) == 2
    folder = tmp_path / "s" / "phones"
    (folder / "P_to_R.npz").unlink()  # as after an interruption: the facts are there already
    runner.run("s", library, tmp_path, say=said.append)
    assert len(said) == 3 and "P to R" in said[-1]
    found, facts = runner.read_back(folder, "P to R")
    assert list(found) == ["knn"] and facts["task"] == "P to R" and facts["scans"]["test"] == 140
    assert not list(folder.glob("*.part*"))
    json.loads((folder / "P_to_Q.json").read_text(encoding="utf-8"))


def test_missing_positions_name_the_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="radiomap-drift run"):
        runner.read_back(tmp_path, "P to Q")
