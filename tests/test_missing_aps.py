"""Visibility-calibrated matching. Nothing outside this file needs `matching.missing_aps`."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from radiomap_drift import cli, own_data, runner
from radiomap_drift.matching import missing_aps as vcm
from radiomap_drift.matching import nearest, reported_only
from radiomap_drift.radiomap import Task, with_level
from radiomap_drift.scenarios import unroll

SCENARIO = unroll.scenario("missing_aps")


def error(found, truth):
    return np.linalg.norm(found - truth, axis=1).mean()


def test_the_rising_fit_against_known_cases():
    np.testing.assert_allclose(vcm.rising_fit([1, 3, 2, 4], [1, 1, 1, 1]), [1, 2.5, 2.5, 4])
    np.testing.assert_allclose(vcm.rising_fit([3, 1], [3, 1]), [2.5, 2.5])
    np.testing.assert_allclose(vcm.rising_fit([4, 3, 2, 1], [1, 1, 1, 1]), [2.5] * 4)


def test_the_same_phone_hears_the_same(one_floor):
    hearing = vcm.compare_hearing(one_floor["map_dbm"], one_floor["map_dbm"])
    assert hearing.ratio == 1
    np.testing.assert_allclose(hearing.by_ap, 1, atol=1e-9)


def test_a_phone_that_misses_every_second_reading():
    rng = np.random.default_rng(0)
    scans = rng.uniform(-90, -40, (400, 10))
    half = np.where(rng.random(scans.shape) < 0.5, scans, np.nan)
    hearing = vcm.compare_hearing(scans, half)
    assert hearing.ratio == pytest.approx(0.5, abs=0.02)
    np.testing.assert_allclose(hearing.by_ap, 0.5, atol=0.1)


def test_weak_levels_are_missed_first(one_floor):
    hearing = vcm.compare_hearing(one_floor["map_dbm"], one_floor["pool_dbm"])
    assert (np.diff(hearing.by_level) >= -1e-12).all()
    weak, strong = vcm.bin_of(np.array([-63.0, -45.0]))
    assert hearing.by_level[weak] < 0.7 and hearing.by_level[strong] > 0.9


def test_a_tiny_pool_moves_the_estimate_little(one_floor):
    few = vcm.compare_hearing(one_floor["map_dbm"], one_floor["pool_dbm"][:1])
    expected = few.expected_by_ap
    assert np.abs(few.by_ap - expected).max() < np.abs(1 - expected).max() + 0.2


def test_the_charge_lies_between_nothing_and_that_of_knn():
    centre = np.array([[-110.0, -80.0, -80.0, -80.0]])
    probability = np.array([[1.0, 1.0, 0.0, 0.5]])
    cost = vcm.charge(centre, probability, spread_db=4)
    np.testing.assert_allclose(cost, [[0, 900, 0, -2 * 16 * np.log(0.5)]])
    assert (cost <= nearest.charge_for_silence(centre)).all()


def test_with_certain_hearing_vcm_is_knn_and_with_none_it_drops_the_ap(one_floor, monkeypatch):
    args = [one_floor[p] for p in ("map_xy", "map_dbm", "pool_dbm", "test_dbm")]
    for p, same in (
        (1.0, nearest.locate(args[0], with_level(args[1]), with_level(args[3]), 3)),
        (0.0, reported_only.leave_out_missing(args[0], args[1], args[3], 3)),
    ):
        monkeypatch.setattr(
            vcm.Hearing, "probability", lambda self, centre, by_ap, p=p: np.full_like(centre, p)
        )
        np.testing.assert_allclose(vcm.locate(*args, 3), same, atol=1e-9)


def test_vcm_helps_a_phone_that_misses_aps_and_nobody_else(one_floor):
    xy, own, k = one_floor["map_xy"], one_floor["map_dbm"], 3
    plain = nearest.locate(xy, with_level(own), with_level(one_floor["test_dbm"]), k)
    found = vcm.locate(xy, own, one_floor["pool_dbm"], one_floor["test_dbm"], k)
    assert error(found, one_floor["test_xy"]) < error(plain, one_floor["test_xy"]) - 0.5
    same = vcm.locate(xy, own, own, own, k)
    assert error(same, xy) == pytest.approx(
        error(nearest.locate(xy, *[with_level(own)] * 2, k), xy), abs=0.1
    )


def test_the_spread_of_repeated_readings():
    rng = np.random.default_rng(1)
    xy = np.repeat(np.arange(200.0)[:, None] * [1, 0], 5, axis=0)
    level = np.repeat(rng.integers(-80, -40, (200, 3)), 5, axis=0).astype(float)
    noisy = level + rng.normal(0, 4, level.shape)
    found = vcm.spread(xy, noisy)
    assert found["spread_db"] == pytest.approx(4, abs=0.2)
    assert found["spread_points"] == 200 and found["spread_freedom"] == 200 * 4 * 3
    noisy[::5, 0] = np.nan  # an AP that one of the scans missed does not count
    assert vcm.spread(xy, noisy)["spread_freedom"] == 200 * 4 * 2
    assert vcm.spread(xy, level)["spread_db"] == vcm.USUAL_SPREAD_DB  # never varies
    assert vcm.spread(xy[::5], level[::5])["spread_db"] == vcm.USUAL_SPREAD_DB  # one scan each


def test_completing_a_scan_keeps_what_it_reported(one_floor):
    parts = [one_floor[p] for p in ("map_xy", "map_dbm", "pool_dbm", "test_dbm")]
    full = vcm.fill_missing(*parts, 3)
    heard = np.isfinite(one_floor["test_dbm"])
    np.testing.assert_array_equal(full[heard], one_floor["test_dbm"][heard])
    assert np.isfinite(full).all()


@pytest.fixture
def task(one_floor):
    parts = {f"{r}_dbm": one_floor[f"{r}_dbm"] for r in ("map", "pool", "test")}
    return Task(
        "made up", "a", one_floor["map_xy"], no_shift_dbm=one_floor["map_dbm"], source="a", **parts
    )


def test_switching_depends_on_who_hears_more(task):
    methods = runner.methods_of(SCENARIO)
    here = {m: methods[m] for m in ("vcm", "vcm_then_coral", "vcm_or_coral", "vcm_no_shift")}
    bench = runner.Workbench(task)
    found = runner.place_all(bench, here)
    assert bench.facts["ratio"] < 1 and not bench.facts["switched"]
    np.testing.assert_array_equal(found["vcm_or_coral"], found["vcm"])
    task.map_dbm, task.pool_dbm = task.pool_dbm, task.map_dbm[: len(task.pool_dbm)]
    task.map_xy = task.map_xy[::6].repeat(4, axis=0)
    bench = runner.Workbench(task)
    found = runner.place_all(bench, here)
    assert bench.facts["ratio"] > 1 and bench.facts["switched"]
    np.testing.assert_array_equal(found["vcm_or_coral"], found["vcm_then_coral"])


def test_the_scenario_names_only_methods_and_shifts_that_exist():
    methods = set(runner.methods_of(SCENARIO))
    rules = SCENARIO["scoring"]
    questions = [q for family in rules["planned_tests"].values() for q in family]
    for q in [*questions, *rules["against_others"].values()]:
        assert {q["method"], *q["against"]} <= methods
        assert set(q["shifts"]) <= set(SCENARIO["shifts"])


def test_run_and_score_without_torch(two_phones, tmp_path, monkeypatch, capsys):
    phones = {
        "survey": "made_up",
        "for_each": {"used": ["Q"]},
        "name": "P to {used}",
        "map": {"part": "train", "phone": "P"},
        "pool": {"part": "train", "phone": "$used"},
        "test": {"part": "test", "phone": "$used"},
    }
    others = {"shifts": ["phones"], "method": "vcm", "against": ["knn", "reported_only"]}
    small = {
        "methods_from": SCENARIO["methods_from"],
        "shifts": {"phones": phones},
        "methods": {"knn": {}, "vcm": {}, "reported_only": {}},
        "scoring": {
            "margin_m": 0.5,
            "draws": 200,
            "seed": 1,
            "planned_tests": {"plan": [{"question": "?", **others, "asks": "no loss"}]},
            "against_others": {"plan": others},
        },
        "checks": {
            "older": {"use": "against_reference", "shifts": ["phones"], "pairs": [["vcm", "knn"]]}
        },
    }
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(unroll, "scenario", lambda name: small)
    monkeypatch.setattr(cli, "Library", lambda data: SimpleNamespace(open=lambda *a: two_phones))
    cli.main(["run", "missing_aps"])
    cli.main(["score", "missing_aps", "--out", "outcomes"])
    capsys.readouterr()
    cli.main(["score", "missing_aps"])
    assert capsys.readouterr().out.count(": the same") == 6
    tests = pd.read_csv(tmp_path / "rescored" / "missing_aps" / "planned_tests.csv")
    assert tests["supported"].tolist() == [True]


def test_own_data_offers_vcm(one_floor, tmp_path):
    for name in ("map", "test"):
        xy = one_floor[f"{name}_xy"]
        levels = pd.DataFrame(one_floor[f"{name}_dbm"]).add_prefix("ap")
        levels.assign(x=xy[:, 0], y=xy[:, 1]).to_csv(tmp_path / f"{name}.csv", index=False)
    sheets = [
        own_data.read_sheet(tmp_path / f"{n}.csv", own_data.Layout()) for n in ("map", "test")
    ]
    rows = own_data.compare(*sheets, draws=200).table.set_index("method")
    assert rows.loc["vcm", "against"] == "knn"
    assert rows.loc["vcm", "mean_error_m"] < rows.loc["knn", "mean_error_m"]


# ----------------------------------------------------------------- the texts and the tables
ROOT = Path(__file__).parents[1]
README = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
PAGE = " ".join((ROOT / "docs" / "visibility-matching.md").read_text(encoding="utf-8").split())
SHIFTS = [
    "phones_tuji",
    "facing_library",
    "months_library",
    "months_office",
    "phones_campus",
    "phones_dlulib",
    "phones_tampere",
]


def outcome(name, index):
    return pd.read_csv(ROOT / "outcomes" / "missing_aps" / f"{name}.csv").set_index(index)


def test_the_table_in_the_readme():
    errors = outcome("mean_errors", ["shift", "method"])["mean_error_m"]
    tasks = outcome("mean_errors", ["shift", "method"])["tasks"]
    planned = outcome("planned_tests", "question")
    lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    start = next(
        i for i, line in enumerate(lines) if line.startswith("| Shift | Tasks | KNN | VCM")
    )
    for shift, line in zip(SHIFTS, lines[start + 2 :]):
        cells = [c.strip() for c in line.strip("|").split("|")]
        test = planned[(planned["shift"] == shift) & (planned["reference"] == "knn")].iloc[0]
        difference = f"{test['difference_m']:+.2f} [{test['low_95']:.2f}, {test['high_95']:.2f}]"
        if shift == "phones_dlulib":
            difference = "0.00"
        asked = {"a gain": "gain over 0.5 m", "no loss": "no loss"}[test["asks"]]
        assert cells[1:] == [
            str(tasks[shift, "knn"]),
            f"{errors[shift, 'knn']:.2f}",
            f"{errors[shift, 'vcm']:.2f}",
            difference,
            f"{asked}: {'yes' if test['supported'] else 'no'}",
            f"{errors[shift, 'heq_knn']:.2f}",
            f"{errors[shift, 'coral_knn']:.2f}",
            f"{errors[shift, 'ot_knn']:.2f}",
        ]


def test_numbers_on_the_page():
    older = outcome("older_rules", ["shift", "method"])["difference_m"]
    without = outcome("leave_one_device_out", "left_out").sort_values("its_difference_m").iloc[0]
    days = outcome("days_together", ["drawn", "method"])
    switched = outcome("switching", "shift")
    parts = outcome("planned_test_parts", ["shift", "reference"])["difference_m"]
    seeds = outcome("campus_seeds", "seed")["p_holm"]
    tasks = outcome("errors_by_task", "shift").loc["phones_tampere"]
    phone = pd.read_csv(ROOT / "outcomes" / "stress" / "phone_difference.csv")
    s20 = phone.set_index(["mapped", "used"]).loc[("S20", "A12")]
    vcm_days = days.loc[("phone x day", "vcm")]
    others = outcome("against_others", ["plan", "reference", "shift"]).sort_index()
    share = others.loc[("first plan", "vcm_share_only")]
    assert (share["verdict"] == "equivalent").all() and len(share) == 5
    of_shares = f"({share['difference_m'].min():.2f} to {share['difference_m'].max():+.2f} m)"
    facing = {m: others.loc[("first plan", f"{m}_knn", "facing_library")] for m in ("coral", "ot")}
    assert facing["coral"]["verdict"] == "worse" and facing["ot"]["verdict"] == "inconclusive"
    behind = {
        m: f"{r['difference_m']:.2f} m [{r['low_95']:.2f}, {r['high_95']:.2f}]"
        for m, r in facing.items()
    }
    heq = outcome("vcm_against_heq", "shift")["difference_m"]
    campus = others.loc[("first plan", "heq_knn", "phones_campus")]
    ahead = [-campus[c] for c in ("difference_m", "high_95", "low_95")]
    a12 = outcome("one_phone_as_target", "used")
    means = outcome("mean_errors", ["shift", "method"])["mean_error_m"]
    for text, phrase in (
        (PAGE, f"from {s20['same_phone_m']:.2f} to {s20['its_reported_aps_m']:.2f} m"),
        (PAGE, f"{parts['phones_tuji', 'reported_only']:.2f} to `reported_only`"),
        (PAGE, f"{parts['phones_tuji', 'strongest_ap']:.2f} to `strongest_ap`"),
        (PAGE, f"between {seeds.min():.3f} and {seeds.max():.3f} and is below 0.05 twice"),
        (PAGE, of_shares),
        (README, of_shares),
        (PAGE, f"worse than CORAL, by {behind['coral']}"),
        (PAGE, f"OT is {behind['ot']} ahead"),
        (README, f"CORAL is {facing['coral']['difference_m']:.2f} m better than VCM"),
        (PAGE, f"loses {heq['phones_dlulib']:.2f} m"),
        (PAGE, f"gains {-heq['phones_tampere']:.2f} m"),
        (PAGE, "gains {:.2f} m [{:.2f}, {:.2f}]".format(*ahead)),
        (PAGE, f"from {a12.loc['A12', 'knn']:.2f} to {a12.loc['A12', 'vcm']:.2f} m (4 tasks)"),
        (
            PAGE,
            f"from {means['months_campus', 'knn']:.2f} to {means['months_campus', 'vcm']:.2f} m",
        ),
        (PAGE, f"nothing in the first place ({means['phones_dlulib', 'knn_no_shift']:.2f} m"),
        (PAGE, f"gains {-without['its_difference_m']:.2f} m"),
        (PAGE, f"the mean gain is {-without['without_it_m']:.2f} m"),
        (README, f"the gain is {-without['without_it_m']:.2f} m without the one task"),
        (PAGE, f"to [{vcm_days['low_95']:.2f}, {vcm_days['high_95']:.2f}]"),
        (PAGE, f"by {-older['phones_tuji', 'reported_only']:.2f} and"),
        (PAGE, f"by {older['phones_tampere', 'reported_only']:.2f} and"),
        (README, f"makes KNN {older['phones_tampere', 'reported_only']:.2f} m worse"),
        (PAGE, f"{switched.loc['phones_tampere', 'difference_on_switched_m']:.2f} m worse"),
        (PAGE, f"In {(tasks['vcm'] > tasks['knn']).sum()} of the {len(tasks)} tasks"),
    ):
        assert phrase in text, phrase
    assert (seeds < 0.05).sum() == 2
    by_task = outcome("errors_by_task", "shift")
    clearly_worse = (by_task["vcm"] - by_task["knn"] > 0.1).groupby(level=0).sum()
    for shift, count in (
        ("facing_library", "2 of 96"),
        ("months_office", "2 of 9 "),
        ("phones_campus", "4 of 12"),
        ("months_campus", "2 of 11"),
        ("phones_tampere", "9 of 46"),
    ):
        assert count in PAGE and count.split()[0] == str(clearly_worse[shift])
    assert clearly_worse[["phones_tuji", "months_library"]].tolist() == [0, 0]


def test_every_table_is_named_on_the_page():
    """And under one heading only, so that what was planned and what came later stay apart."""
    planned, later = PAGE.split("## Planned beforehand")[1].split("## Added after the scoring")
    for path in (ROOT / "outcomes" / "missing_aps").glob("*.csv"):
        if path.stem not in ("planned_tests", "planned_test_parts", "days_together"):
            named = [f"`{path.stem}" in part for part in (planned, later)]
            assert sum(named) == 1, path.stem
