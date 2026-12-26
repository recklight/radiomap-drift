import numpy as np
import pandas as pd
import pytest

from radiomap_drift import scoring
from radiomap_drift.scenarios.unroll import Answer
from radiomap_drift.scoring import PlaceDraws, ShiftErrors, chances, holm, middle_95

RULES = {"margin_m": 0.5, "draws": 2000, "seed": 1}


def answer(places, group="all", xy=None):
    place = np.array([f"{p}@{group}" for p in places])
    xy = np.zeros((len(place), 2)) if xy is None else xy
    return Answer(group, xy, place, xy, place, xy, pd.DataFrame(index=range(len(place))))


def made_up_errors(errors, group="all", rules=RULES):
    """`errors`: task -> method -> error of each scan. Two scans per place."""
    some = next(iter(errors.values()))
    size = np.shape(next(iter(some.values())))[-1]
    answers = {task: answer(np.repeat(np.arange(size // 2), 2), group) for task in errors}
    return ShiftErrors(
        {t: {m: np.asarray(e, float) for m, e in of.items()} for t, of in errors.items()},
        answers,
        rules,
    )


@pytest.fixture
def shift():
    rng = np.random.default_rng(5)
    base = rng.gamma(4, 1, (3, 80))
    return made_up_errors(
        {
            f"task {i}": {
                "knn": base[i],
                "good": base[i] - 1,
                "same": base[i] + 0.05,
                "mlp": np.stack([base[i] + s for s in range(5)]),
                "knn_no_shift": base[i] / 2,
            }
            for i in range(3)
        }
    )


def test_draws_repeat_and_groups_keep_their_size():
    places = {"a": {"1", "2", "3"}, "b": {"4", "5"}}
    draws = PlaceDraws(places, seed=7, draws=500)
    np.testing.assert_array_equal(draws.times, PlaceDraws(places, seed=7, draws=500).times)
    of_a = [draws.column[p] for p in "123"]
    of_b = [draws.column[p] for p in "45"]
    assert (draws.times[:, of_a].sum(axis=1) == 3).all()
    assert (draws.times[:, of_b].sum(axis=1) == 2).all()


def test_a_drawn_place_brings_all_its_scans():
    draws = PlaceDraws({"a": {"1", "2"}}, seed=0, draws=300)
    means = draws.drawn_means(np.array([1.0, 3.0, 10.0]), np.array(["1", "1", "2"]))
    only_first = draws.times[:, draws.column["2"]] == 0
    once_each = draws.times[:, draws.column["2"]] == 1
    assert np.allclose(means[only_first], 2) and np.allclose(means[once_each], 14 / 3)


def test_a_draw_without_any_place_of_a_task_leaves_it_out():
    errors = {"t1": {"m": [1.0, 1.0]}, "t2": {"m": [3.0, 3.0]}}
    s = ShiftErrors(
        {t: {m: np.array(e) for m, e in of.items()} for t, of in errors.items()},
        {"t1": answer(["1", "1"]), "t2": answer(["2", "2"])},
        RULES,
    )
    assert set(np.unique(s.mean_draws("m"))) == {1.0, 2.0, 3.0}
    assert s.mean("m") == 2.0


def test_all_methods_of_a_shift_use_the_same_draws(shift):
    d = shift.minus("good", "knn")
    assert d.mean == pytest.approx(-1)
    np.testing.assert_allclose(d.draws, -1)  # no spread is left when the difference is constant


def test_errors_of_a_network_are_averaged_over_its_seeds(shift):
    assert shift.mean("mlp") == pytest.approx(shift.mean("knn") + 2)
    assert shift.only(seed=4).mean("mlp") == pytest.approx(shift.mean("knn") + 4)


def test_chances_by_hand():
    draws = np.array([-1.0, -0.6, -0.4, 0.2, np.nan])
    p = chances(draws, 0.5)
    assert p["p_better"] == pytest.approx(3 / 5)
    assert p["p_worse"] == pytest.approx(1)
    assert p["p_equivalent"] == pytest.approx(3 / 5)
    assert p["p_no_loss"] == pytest.approx(1 / 5)


def test_interval_leaves_out_empty_draws():
    found = middle_95(np.append(np.arange(101.0), np.nan))
    assert found == {"low_95": 2.5, "high_95": 97.5}


def test_holm_by_hand():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03, 0.5]), [0.04, 0.09, 0.09, 0.5])
    np.testing.assert_allclose(holm([0.6, 0.7]), [1, 1])


def test_verdicts(shift):
    pairs = [("good", "knn"), ("knn", "good"), ("same", "knn")]
    table = scoring.compared({"s": shift}, pairs, 0.5)
    assert table["verdict"].tolist() == ["better", "worse", "equivalent"]
    noisy = made_up_errors(
        {"t": {"a": np.tile([0.0, 0, 4, 4], 5), "b": np.tile([4.0, 4, 0, 0], 5)}}
    )
    assert scoring.compared({"s": noisy}, [("a", "b")], 0.5)["verdict"].tolist() == ["inconclusive"]


def test_better_and_worse_are_one_family_of_twice_the_size(shift):
    table = scoring.compared({"s": shift}, [("good", "knn"), ("same", "knn")], 0.5)
    smallest = 1 / 2001
    assert table["p_better_holm"][0] == pytest.approx(4 * smallest)
    assert table["p_equivalent_holm"][1] == pytest.approx(2 * smallest)


def test_a_gain_has_to_be_there_in_every_shift(shift):
    weak = made_up_errors({"t": {"knn": np.full(20, 3.0), "good": np.full(20, 2.7)}})
    own = {"good": "knn"}
    assert scoring.gains_everywhere({"a": shift}, own, 0.5)["everywhere"].all()
    both = scoring.gains_everywhere({"a": shift, "b": weak}, own, 0.5)
    assert not both["everywhere"].any() and (both["largest_p"] == 1).all()
    assert scoring.gains_everywhere({"a": shift, "b": weak}, own, 0.2)["everywhere"].all()


def test_reduced_leaves_out_a_shift_or_a_task(shift):
    assert list(scoring.reduced({"a": shift, "b": shift}, without_shift="b")) == ["a"]
    rest = scoring.reduced({"a": shift}, without_task="task 1")["a"]
    assert rest.tasks == ["task 0", "task 2"]


def test_the_cost_of_a_shift_uses_the_scans_without_one(shift):
    table = scoring.cost_of_shift({"s": shift}, locators=("knn",)).set_index("task")
    assert table.loc["all", "cost_m"] == pytest.approx(shift.mean("knn") / 2)
    assert len(table) == 4


def test_typical_errors_by_hand():
    s = made_up_errors({"a": {"m": [1.0, 2, 3, 4]}, "b": {"m": [[5.0, 5, 5, 5], [7, 7, 7, 7]]}})
    s.errors["a"]["m"] = np.array([[1.0, 2, 3, 4]] * 2)
    row = scoring.typical_errors({"s": s}).iloc[0]
    assert row["median_error_m"] == pytest.approx((2.5 + 6) / 2)
    assert row["p90_error_m"] == pytest.approx((3.7 + 6) / 2)
    assert row["sd_over_seeds_m"] == pytest.approx(np.std([3.75, 4.75], ddof=1))
    assert row["median_over_tasks_m"] == pytest.approx((2.5 + 6) / 2)


def test_tasks_past_the_margin_are_counted():
    s = made_up_errors(
        {
            f"t{i}": {"m": np.full(4, 3 + d), "r": np.full(4, 3.0)}
            for i, d in enumerate([-2, -0.5, 0.4, 0.5])
        }
    )
    row = scoring.by_task({"s": s}, [("m", "r")], 0.5).iloc[0]
    assert (row["tasks_better"], row["tasks_worse"]) == (2, 1)
    assert row["median_over_tasks_m"] == pytest.approx(-0.05)
    assert row["percent"] == pytest.approx(100 * -0.4 / 3)


def test_a_planned_question_with_parts_needs_all_of_them(shift):
    ask = {"shifts": ["s"], "method": "good", "asks": "a gain"}
    plan = {
        "one": [{**ask, "question": "both?", "against": ["knn", "same"]}],
        "two": [
            {**ask, "question": "not this", "against": ["good"]},
            {**ask, "question": "no loss", "against": ["good"], "asks": "no loss"},
        ],
    }
    tests, parts = scoring.planned_tests({"s": shift}, plan, 0.5)
    assert tests["supported"].tolist() == [True, False, True]
    assert parts["reference"].tolist() == ["knn", "same"]  # only the question that has parts
    assert tests["p_holm"][2] == pytest.approx(2 * tests["p"][2])  # corrected within its family


def test_positions_outside_the_map_are_refused():
    box = np.array([[0.0, 0], [10, 5]])
    scoring.check_inside_map("t", {"m": np.array([[10 + 2e-6, 0]])}, box)
    for bad in ([[10.1, 0.0]], [[np.nan, 0.0]]):
        with pytest.raises(ValueError, match="outside the map"):
            scoring.check_inside_map("t", {"m": np.array(bad)}, box)


def test_a_map_no_better_than_its_centre_is_refused():
    xy = np.random.default_rng(0).uniform(0, 10, (40, 2))
    a = answer(np.arange(40), xy=xy)
    far = np.linalg.norm(xy - xy.mean(axis=0), axis=1)
    good, bad = (ShiftErrors({"t": {"knn_no_shift": far * f}}, {"t": a}, RULES) for f in (0.5, 0.8))
    scoring.check_map_works("s", good)
    with pytest.raises(ValueError, match="centre of the map"):
        scoring.check_map_works("s", bad)


def test_unlike_finds_changed_numbers_words_and_holes(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    table = pd.DataFrame(
        {"m": ["a", "b", "c"], "x": [1.0, 2.0, np.nan], "n": [1, 2, 3], "note": ["", "p", ""]}
    )
    scoring.write({"t": table}, old)
    scoring.write({"t": table}, new)
    assert scoring.unlike(old, new, "t") == "the same"
    scoring.write({"t": table.assign(x=table["x"] * (1 + 1e-13))}, new)
    assert scoring.unlike(old, new, "t") == "the same"
    changed = table.assign(m=["a", "b", "d"], x=[1.0, 2.25, 3.0])
    scoring.write({"t": changed}, new)
    said = scoring.unlike(old, new, "t").splitlines()
    assert said[0] == "2 of 3 rows differ, numbers by up to 0.25"
    assert said[1].strip() == "line 3, b, p: x" and said[2].strip() == "line 4, c, nan: m, x"
    scoring.write({"t": pd.concat([table] * 9)}, old)
    scoring.write({"t": pd.concat([table.assign(n=0)] * 9)}, new)
    assert scoring.unlike(old, new, "t").splitlines()[-1].strip() == "and 17 more"
    scoring.write({"t": table[:2]}, new)
    assert "other rows" in scoring.unlike(old, new, "t")
    assert "nothing" in scoring.unlike(old, new, "u")
