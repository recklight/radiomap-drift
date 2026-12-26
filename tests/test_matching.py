import numpy as np
import pytest

from radiomap_drift.matching import nearest, reported_only
from radiomap_drift.radiomap import with_level

LINE = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])


def test_the_nearest_point_is_found_and_k_points_are_averaged():
    values = np.array([[-40.0, -80], [-50, -70], [-60, -60], [-70, -50]])
    scan = np.array([[-51.0, -69]])
    np.testing.assert_allclose(nearest.locate(LINE, values, scan, 1), [[1, 0]])
    np.testing.assert_allclose(nearest.locate(LINE, values, scan, 3), [[1, 0]])
    np.testing.assert_allclose(nearest.locate(LINE, values, scan, 99), [[1.5, 0]])


def test_scans_of_one_point_are_averaged_first():
    xy = np.array([[0.0, 0], [0, 0], [1, 0]])
    values = np.array([[-40.0], [-60], [-52]])
    # -50 on average at the first point, although no scan there is nearer to -50.5 than -52
    np.testing.assert_allclose(nearest.locate(xy, values, np.array([[-50.5]]), 1), [[0, 0]])


def test_equal_distances_go_to_the_first_point():
    values = np.array([[-50.0], [-50], [-50], [-50]])
    np.testing.assert_allclose(nearest.locate(LINE, values, np.array([[-50.0]]), 1), [[0, 0]])


def test_a_weighted_average_leans_to_the_nearer_point():
    squared = np.array([[1.0, 9.0]])
    found = nearest.average_nearest(squared, LINE[:2], 2, weighted=True)
    np.testing.assert_allclose(found, [[0.25, 0]])


def test_whole_points_are_held_out(one_floor):
    place = [tuple(p) for p in one_floor["map_xy"]]
    masks = list(nearest.held_out(one_floor["map_xy"]))
    assert len(masks) == 5
    for out in masks:
        inside = {p for p, o in zip(place, out) if not o}
        outside = {p for p, o in zip(place, out) if o}
        assert not inside & outside and len(outside) == round(0.2 * 35)


def test_the_smaller_k_wins_a_tie():
    values = np.full((4, 2), -60.0)
    k, _ = nearest.best_k(np.zeros((4, 2)) + [[0, 0], [0, 0], [1, 0], [1, 0]], values)
    assert k == 1


def test_the_held_out_error_is_that_of_the_chosen_k(one_floor):
    values = with_level(one_floor["map_dbm"])
    k, error = nearest.best_k(one_floor["map_xy"], values)
    by_hand = []
    for out in nearest.held_out(one_floor["map_xy"]):
        found = nearest.locate(one_floor["map_xy"][~out], values[~out], values[out], k)
        by_hand.append(np.linalg.norm(found - one_floor["map_xy"][out], axis=1).mean())
    assert k in nearest.K_CHOICES and error == pytest.approx(np.mean(by_hand))


@pytest.mark.parametrize("ignore", [False, True])
def test_the_split_distance_against_a_plain_loop(one_floor, ignore):
    scans = one_floor["test_dbm"][:20]
    _, centre = nearest.points_and_means(one_floor["map_xy"], one_floor["map_dbm"])
    charge = np.zeros_like(centre) if ignore else nearest.charge_for_silence(centre)
    by_hand = np.zeros((len(scans), len(centre)))
    for i, scan in enumerate(scans):
        for j, point in enumerate(centre):
            for level, mean in zip(scan, point):
                if np.isfinite(level):
                    by_hand[i, j] += (level - mean) ** 2
                elif not ignore:
                    by_hand[i, j] += (-110 - mean) ** 2
    np.testing.assert_allclose(nearest.split_distance(scans, centre, charge), by_hand, atol=1e-6)


def test_leaving_out_the_missing_aps_helps_when_the_phone_misses_them(one_floor):
    xy, k = one_floor["map_xy"], 3
    plain = nearest.locate(
        xy, with_level(one_floor["map_dbm"]), with_level(one_floor["test_dbm"]), k
    )
    kept = reported_only.leave_out_missing(xy, one_floor["map_dbm"], one_floor["test_dbm"], k)
    error, other = (np.linalg.norm(f - one_floor["test_xy"], axis=1).mean() for f in (kept, plain))
    assert error < other - 0.5


RULES = {
    "strongest": lambda *a: reported_only.by_differences(*a, to_strongest=True),
    "pairs": lambda *a: reported_only.by_differences(*a, to_strongest=False),
    "order": reported_only.by_rank_correlation,
}


@pytest.mark.parametrize("rule", RULES.values(), ids=RULES)
def test_a_constant_offset_changes_nothing(one_floor, rule):
    scans = one_floor["test_dbm"]
    a = rule(one_floor["map_xy"], one_floor["map_dbm"], scans, 3)
    b = rule(one_floor["map_xy"], one_floor["map_dbm"], scans - 9, 3)
    np.testing.assert_allclose(a, b, atol=1e-9)


@pytest.mark.parametrize("rule", RULES.values(), ids=RULES)
def test_too_few_shared_aps(rule):
    nan = np.nan
    dbm = np.array(
        [[-50.0, -60, -70, nan], [-52, -61, nan, -70], [-55, nan, nan, -60], [nan, nan, nan, -50]]
    )
    scan = np.array([[-50.0, -60, -70, nan]])  # shares three APs with the first point only
    np.testing.assert_allclose(rule(LINE, dbm, scan, 3), [LINE[0]])
    nothing = np.array([[nan, nan, nan, -50.0]])
    np.testing.assert_allclose(rule(LINE, dbm, nothing, 3), [LINE.mean(axis=0)])


def test_the_pairs_rule_is_the_mean_over_all_pairs_of_aps():
    dbm = np.array([[-50.0, -62, -71], [-58, -55, -66]])
    scan = np.array([-51.0, -57, -70])
    by_hand = []
    for point in dbm:
        d = scan - point
        by_hand.append(np.mean([(a - b) ** 2 for i, a in enumerate(d) for b in d[i + 1 :]]) / 2)
    nearest_point = int(np.argmin(by_hand))
    found = reported_only.by_differences(LINE[:2], dbm, scan[None], 1, to_strongest=False)
    np.testing.assert_allclose(found, [LINE[nearest_point]])
