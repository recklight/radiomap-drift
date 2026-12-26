import numpy as np
import pandas as pd
import pytest

from radiomap_drift.radiomap import ScanTable, place_names, survey_points
from radiomap_drift.scenarios import unroll


@pytest.fixture
def two_floors():
    about = pd.DataFrame(
        [
            (floor, phone, part)
            for floor in (1, 2)
            for phone in ("P", "Q", "R")
            for part in ("train", "test")
            for _ in range(3)
        ],
        columns=["floor", "phone", "part"],
    )
    xy = np.column_stack([np.arange(len(about)) % 3, np.zeros(len(about))]).astype(float)
    dbm = np.full((len(about), 4), -60.0)
    dbm[(about["phone"] == "P").to_numpy(), 1] = np.nan  # P never hears the second AP
    dbm[:, 3] = np.nan
    return ScanTable(xy, dbm, about.assign(place=place_names(xy)))


SHIFT = {
    "for_each": {
        "floor": {"values_of": "floor"},
        "mapped": {"values_of": "phone"},
        "used": {"values_of": "phone"},
    },
    "skip_equal": ["mapped", "used"],
    "name": "floor {floor}, {mapped} to {used}",
    "group": "floor {floor}",
    "map": {"part": "train", "floor": "$floor", "phone": "$mapped"},
    "pool": {"part": "train", "floor": "$floor", "phone": "$used"},
    "test": {"part": "test", "floor": "$floor", "phone": "$used"},
    "no_shift": {"part": "test", "floor": "$floor", "phone": "$mapped"},
}


def test_every_ordered_pair_on_every_floor(two_floors):
    tasks = list(unroll.tasks("s", SHIFT, two_floors))
    assert len(tasks) == 2 * 6
    assert tasks[0].name == "floor 1, P to Q"
    assert len({t.source for t in tasks}) == 6  # a map serves two tasks


def test_a_task_has_no_true_positions(two_floors):
    task = next(unroll.tasks("s", SHIFT, two_floors))
    assert [f for f in vars(task) if "xy" in f] == ["map_xy"]


def test_aps_nobody_heard_on_the_map_are_dropped(two_floors):
    widths = {t.name: t.test_dbm.shape[1] for t in unroll.tasks("s", SHIFT, two_floors)}
    assert widths["floor 1, P to Q"] == 2 and widths["floor 1, Q to P"] == 3


def test_the_same_spot_on_two_floors_is_two_places(two_floors):
    answers = unroll.answers(SHIFT, two_floors)
    a, b = (answers[f"floor {f}, P to Q"].test_place for f in (1, 2))
    assert not set(a) & set(b)
    assert a[0] == "0.000,0.000@floor 1"


def test_not_except_and_least_sizes(two_floors):
    shift = {
        "for_each": {
            "at": {"values_of": ["floor", "phone"], "except": [{"floor": 2, "phone": "R"}]}
        },
        "name": "floor {at[floor]}, {at[phone]}",
        "map": {"floor": "$at.floor", "phone": {"not": "$at.phone"}},
        "pool": "test",
        "test": {"part": "test", "floor": "$at.floor", "phone": "$at.phone"},
    }
    tasks = list(unroll.tasks("s", shift, two_floors))
    assert len(tasks) == 5
    assert len(tasks[0].map_xy) == 12
    np.testing.assert_array_equal(tasks[0].pool_dbm, tasks[0].test_dbm)
    assert tasks[0].no_shift_dbm is None
    assert not list(unroll.tasks("s", {**shift, "at_least": {"test": 4}}, two_floors))


def test_a_role_without_scans_is_an_error(two_floors):
    with pytest.raises(ValueError, match="no scans for pool"):
        list(unroll.tasks("s", {**SHIFT, "pool": {"phone": "nobody"}}, two_floors))


def test_unknown_scenario():
    with pytest.raises(ValueError, match="adaptation"):
        unroll.scenario("no such thing")


def test_points_are_grouped_to_a_millimetre_but_keep_their_own_coordinates():
    xy = np.array([[1.0002, 0.0], [5.0, 0.0], [1.0004, 0.0]])
    points, member = survey_points(xy)
    assert member.tolist() == [0, 1, 0]
    assert points[0, 0] == pytest.approx(1.0003, abs=1e-12)
