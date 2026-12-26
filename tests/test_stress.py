from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from radiomap_drift import stress
from radiomap_drift.radiomap import place_names
from radiomap_drift.scenarios.unroll import Answer
from radiomap_drift.scoring import ShiftErrors

RULES = {
    "margin_m": 0.5,
    "draws": 1000,
    "seed": 1,
    "against_heq": {"coral_knn": "heq_knn"},
    "against_own_locator": {"heq_knn": "knn", "coral_knn": "knn"},
}


def lattice(columns=12, rows=10, step=1.0):
    x, y = np.meshgrid(np.arange(columns) * step, np.arange(rows) * step)
    return np.column_stack([x.ravel(), y.ravel()])


@pytest.fixture
def shift():
    """Errors that are alike within squares of 3 m, which single places do not show."""
    rng = np.random.default_rng(0)
    xy = lattice()
    square = (xy // 3).astype(int)
    common = rng.normal(0, 1.2, (4, 4))[square[:, 0], square[:, 1]]
    answers, errors = {}, {}
    for task in ("P to A12", "P to Q"):
        place = place_names(xy)
        answers[task] = Answer("all", xy, place, xy, place, xy, pd.DataFrame(index=range(len(xy))))
        base = 4 + rng.normal(0, 0.1, len(xy))
        errors[task] = {"knn": base, "heq_knn": base, "coral_knn": base - 0.75 + common}
    return ShiftErrors(errors, answers, RULES)


@pytest.fixture
def desk(shift):
    return SimpleNamespace(rules=RULES, shifts={"phones": shift}, shift=lambda name: shift)


def test_squares_start_at_the_corner_and_an_edge_belongs_to_the_next(shift):
    merged, fewest = stress.in_squares(shift, 3)
    place = merged.answers["P to Q"].test_place
    at = {tuple(p): name for p, name in zip(lattice().tolist(), place)}
    assert at[0.0, 0.0] == at[2.0, 2.0] == "0,0@all" and at[3.0, 0.0] == "1,0@all"
    assert fewest == 16


def test_every_floor_has_its_own_corner_and_squares():
    here, there = lattice(4, 4), lattice(4, 4) + 100.5
    answers = {
        f: Answer(f, xy, place_names(xy), xy, place_names(xy), xy, pd.DataFrame(index=range(16)))
        for f, xy in (("1", here), ("2", there))
    }
    two = ShiftErrors({f: {"knn": np.ones(16)} for f in answers}, answers, RULES)
    merged, fewest = stress.in_squares(two, 2)
    assert merged.answers["2"].test_place[0] == "0,0@2"
    assert fewest == 4 and len(merged.draws.column) == 8


def test_neighbours_drawn_together_widen_the_interval(desk):
    table = stress.neighbours_together(desk, [1, 3])
    row = table[table["comparison"] == "against_heq"].set_index("square_m")
    width = row["high_95"] - row["low_95"]
    assert width[3] > 1.5 * width[1]
    assert row["difference_m"].nunique() == 1  # only the draws change


def test_other_margins(desk):
    table = stress.other_margins(desk, [0.1, 1.0])
    passed = table.groupby(["margin_m", "method"])["everywhere"].all()
    assert passed[0.1, "coral_knn"] and not passed[1.0, "coral_knn"] and not passed[0.1, "heq_knn"]


def test_verdicts_under_other_seeds_add_up(desk):
    table = stress.bootstrap_seeds(desk, [0, 3], [{"from": 5, "to": 7}, {"from": 9, "to": 9}])
    words = ["better", "worse", "equivalent", "inconclusive"]
    assert (table[words].sum(axis=1) == 4).all() and table["square_m"].tolist() == [0, 3]


def test_one_target_phone_apart(desk, shift):
    table = stress.one_phone_as_target(desk, "phones", "A12", ["knn"])
    assert table["used"].tolist() == ["A12", "the others"] and table["tasks"].tolist() == [1, 1]
    assert table["knn"].tolist() == [e["knn"].mean() for e in shift.errors.values()]


# ------------------------------------------------------------------------------- pool cuts
def test_random_cuts_repeat_and_halve_every_floor():
    points = {"a": lattice(5, 5), "b": lattice(4, 3)}
    cuts = stress._cuts(points, 5)
    assert len(cuts) == 6
    for halves in cuts.values():
        assert [int((halves[g] == 0).sum()) for g in ("a", "b")] == [12, 6]
    again = stress._cuts(points, 5)
    assert all((cuts[c][g] == again[c][g]).all() for c in cuts for g in points)
    assert len({tuple(halves["a"]) for halves in cuts.values()}) == 6


@pytest.mark.parametrize("axis", [0, 1])
def test_side_to_side_cuts_across_the_longer_side(axis):
    xy = lattice(8, 3)[:, ::-1] if axis else lattice(8, 3)
    half = stress._cuts({"a": xy}, 0)["side to side"]["a"]
    assert xy[half == 0, axis].max() < xy[half == 1, axis].min()


def test_a_scan_belongs_to_the_half_of_its_nearest_point():
    points, half = np.array([[0.0, 0], [2, 0], [4, 0]]), np.array([0, 0, 1])
    xy = np.array([[0.9, 0], [3.2, 0], [1, 0], [3, 0]])  # the last two are midway
    assert stress._half_of(xy, points, half).tolist() == [0, 1, 0, -1]


def test_own_and_other_half_by_hand():
    points = np.array([[0.0, 0], [10, 0]])
    a = SimpleNamespace(test_xy=np.array([[0.0, 0], [10, 0], [5, 0]]), group="all")
    cuts = {"random 0": {"all": np.array([0, 1])}, "side to side": {"all": np.array([1, 0])}}
    found = {}
    for cut in cuts:
        # with the pool of half 0 every scan is 1 m off, with that of half 1 it is 3 m off
        found[f"coral_knn, {cut}, 0"] = a.test_xy + [0, 1]
        found[f"coral_knn, {cut}, 1"] = a.test_xy + [0, 3]
    out = stress._by_side(found, a, points, cuts, ["coral_knn"])
    np.testing.assert_array_equal(out["coral_knn, random, own half"], [1, 3, np.nan])
    np.testing.assert_array_equal(out["coral_knn, random, other half"], [3, 1, np.nan])
    np.testing.assert_array_equal(out["coral_knn, side to side, own half"], [3, 1, np.nan])


def test_the_random_cuts_that_count_are_averaged_scan_by_scan():
    points = np.array([[0.0, 0], [2, 0], [9, 0]])
    a = SimpleNamespace(test_xy=np.array([[1.0, 0]]), group="all")  # midway between two points
    cuts = {"random 0": {"all": np.array([0, 1, 1])}, "random 1": {"all": np.array([0, 0, 1])}}
    found = {f"m, random {c}, {h}": a.test_xy + [0, 1 + h] for c in (0, 1) for h in (0, 1)}
    out = stress._by_side(found, a, points, cuts, ["m"])
    assert np.isnan(out["m, random 0, own half"]).all()
    np.testing.assert_array_equal(out["m, random, own half"], [1])


@pytest.mark.parametrize(
    ("own", "other", "expected"),
    [
        ((-2, -1), (-2, -0.6), "still there"),
        ((-2, -1), (-0.4, 0.1), "gone"),
        ((-2, -1), (-0.9, -0.2), "cannot tell"),
        ((-2, -1), (-0.9, -0.5), "cannot tell"),
        ((-2, -0.5), (-2, -1), "not judged"),
    ],
)
def test_reading_of_a_cut(own, other, expected):
    a, b = ({"low_95": low, "high_95": high} for low, high in (own, other))
    whole = SimpleNamespace(tasks=["t"])
    assert stress._read_cut(a, b, 0.5, None, ["t"], whole) == expected
    assert stress._read_cut(a, b, 0.5, {"t": None}, ["t"], whole) == ""  # a part gets no reading


# ------------------------------------------------------------------- from a survey of its own
@pytest.fixture
def survey_desk(two_phones):
    config = {
        "survey": "made_up",
        "for_each": {"used": ["Q"]},
        "name": "P to {used}",
        "map": {"part": "train", "phone": "P"},
        "pool": {"part": "train", "phone": "$used"},
        "test": {"part": "test", "phone": "$used"},
        "no_shift": {"part": "test", "phone": "P"},
    }
    return SimpleNamespace(
        rules=RULES,
        scenario={"shifts": {"phones": config}},
        open_survey=lambda shift: (config, two_phones),
        library=SimpleNamespace(open=lambda name: two_phones),
    )


def test_distances_to_the_map(survey_desk):
    row = stress.distances_to_map(survey_desk).iloc[0]
    assert row["map_spacing_m"] == 1.5 and row["tasks"] == 1 and row["test_scans"] == 140
    assert row["scans_at_a_map_point"] == 140 and np.isnan(row["smallest_off_map_m"])


def test_unheard_levels(survey_desk):
    table = stress.unheard_level(survey_desk, "phones", "Q", [-110.0, -80.0])
    first = table[table["comparison"] == "knn against knn at the first level"].iloc[0]
    assert first["difference_m"] == 0
    kept = table[table["comparison"] == "reported_only against knn"].set_index("unheard_dbm")
    assert kept.loc[-110.0, "difference_m"] < -0.5
    # a level near the weak readings makes a missing AP cost less
    assert kept.loc[-80.0, "knn_m"] < kept.loc[-110.0, "knn_m"]


def test_phone_difference_blames_the_missing_aps(survey_desk):
    table = stress.phone_difference(survey_desk, "made_up").set_index(["mapped", "used"])
    row = table.loc["P", "Q"]
    assert row["its_reported_aps_m"] > row["same_phone_m"] + 0.3
    assert row["its_levels_m"] < row["same_phone_m"] + 0.15


# ---------------------------------------------------------------- pieces of a single result
@pytest.fixture
def walks():
    """Three tasks with six scans each, taken on two days; the scans of a day err alike."""
    errors, answers, facts = {}, {}, {}
    for i, task in enumerate(("a", "b", "c")):
        xy = np.column_stack([np.arange(6.0), np.full(6, float(i))])
        about = pd.DataFrame({"phone": task, "day": ["mon"] * 3 + ["tue"] * 3})
        place = place_names(xy)
        answers[task] = Answer("all", xy, place, None, None, xy, about)
        by_day = np.repeat([0.0, 2.0], 3)
        errors[task] = {"knn": np.full(6, 5.0), "rule": 5 - by_day - 3 * (task == "a")}
        errors[task]["either"] = errors[task]["rule" if task == "a" else "knn"]
        facts[task] = {"switched": task != "a", "scans": {"test": 6, "pool": 10 + i}}
    s = ShiftErrors(errors, answers, RULES, facts)
    questions = [
        {"question": "q", "shifts": ["s"], "method": "rule", "against": ["knn"], "asks": "a gain"}
    ]
    return SimpleNamespace(rules={**RULES, "planned_tests": {"plan": questions}}, shift=lambda n: s)


def test_each_task_is_left_out_once(walks):
    table = stress.without_each_task(walks, "s", "rule", "knn")
    assert table["left_out"].tolist() == ["a", "b", "c"]  # the most helpful first
    assert table["its_difference_m"].tolist() == [-4, -1, -1]
    assert table["without_it_m"].tolist() == [-1, -2.5, -2.5]
    assert table["pool_scans"].tolist() == [10, 11, 12] and (table["all_tasks_m"] == -2).all()


def test_switching_is_priced_on_the_tasks_that_switched(walks):
    row = stress.switched(walks, ["s"], "either", "rule").iloc[0]
    assert row["tasks_switched"] == 2 and row["difference_on_switched_m"] == 1
    assert row["difference_m"] == pytest.approx(2 / 3)


def test_scans_of_one_day_drawn_together(walks):
    table = stress.days_together(walks, "s", ["rule"], "knn", ["phone", "day"]).set_index("drawn")
    assert table["difference_m"].nunique() == 1
    width = table["high_95"] - table["low_95"]
    assert width["phone x day"] > width["place"]


def test_a_planned_test_with_other_seeds(walks):
    table = stress.planned_test_seeds(walks, "plan", "s", [5, 6])
    assert table["seed"].tolist() == [1, 5, 6]
    assert table["supported"].all()


def test_the_best_of_the_grid_and_the_default_wins_a_tie(shift, monkeypatch, desk):
    moved = {"coral_knn, strong": 1.0, "coral_knn, same": 0.0, "coral_knn, off": -9.0}

    def read_back(folder, task):
        a = shift.answers[task]
        return {m: a.test_xy + [5 + d, 0] for m, d in moved.items()}, {}

    monkeypatch.setattr(stress.runner, "read_back", read_back)
    for errors in shift.errors.values():
        errors["coral_knn"] = np.full(120, 5.0)
    desk.folder = lambda check, name: None
    grid = {"coral_knn": {"strong": {}, "same": {}}}
    table = stress.tuning(desk, grid, {"coral_knn": {"off": {}}}).set_index("parameters")
    assert table.index.tolist() == ["default", "strong", "same", "off"]
    assert table["best_on_test_labels"].tolist() == [True, False, False, False]
    assert table["mean_error_m"].tolist() == pytest.approx([5, 6, 5, 4])
