"""K nearest neighbours on a radio map, and the choice of k from the map alone."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from ..radiomap import UNHEARD_DBM, mean_per_point, survey_points, with_level

K_CHOICES = (1, 3, 5, 7, 9)
HOLD_OUT_SEED = 20261130


def locate(map_xy: np.ndarray, map_values: np.ndarray, scans: np.ndarray, k: int) -> np.ndarray:
    """Mean position of the k points whose mean scan is nearest to each scan."""
    points, member = survey_points(map_xy)
    centre = mean_per_point(map_values, member)
    # distances that differ only by rounding are ordered by this sum of three terms, so the
    # result depends on writing it this way
    squared = (scans**2).sum(1)[:, None] - 2 * scans @ centre.T + (centre**2).sum(1)[None, :]
    return average_nearest(squared, points, k)


def average_nearest(
    squared: np.ndarray, points: np.ndarray, k: int, weighted: bool = False
) -> np.ndarray:
    """Equal distances go to the point that comes first. `weighted` counts a point by the inverse
    of its distance."""
    nearest = np.argsort(squared, axis=1, kind="stable")[:, : min(k, len(points))]
    if not weighted:
        return points[nearest].mean(axis=1)
    weight = 1.0 / (np.sqrt(np.take_along_axis(squared, nearest, axis=1)) + 1e-9)
    return (points[nearest] * weight[..., None]).sum(axis=1) / weight.sum(axis=1, keepdims=True)


def held_out(map_xy: np.ndarray, times: int = 5, share: float = 0.2) -> Iterator[np.ndarray]:
    """Masks of the map scans to hold out. Whole points are held out, not single scans: a scan is
    easy to place when its neighbours in time stay in the map."""
    _, member = survey_points(map_xy)
    points = member.max() + 1
    rng = np.random.default_rng(HOLD_OUT_SEED)
    for _ in range(times):
        out = rng.choice(points, max(1, round(share * points)), replace=False)
        yield np.isin(member, out)


def best_k(map_xy: np.ndarray, map_values: np.ndarray) -> tuple[int, float]:
    """The k with the lowest mean error on held-out points, the smaller one on a tie, and that
    error."""
    errors = {k: [] for k in K_CHOICES}
    for out in held_out(map_xy):
        for k in K_CHOICES:
            found = locate(map_xy[~out], map_values[~out], map_values[out], k)
            errors[k].append(np.sqrt(((found - map_xy[out]) ** 2).sum(axis=1)).mean())
    mean = {k: float(np.mean(e)) for k, e in errors.items()}
    best = min(K_CHOICES, key=lambda k: (mean[k], k))
    return best, mean[best]


def charge_for_silence(centre: np.ndarray) -> np.ndarray:
    """What KNN adds to the squared distance when a scan does not report an AP: the whole square
    of the level the map has for it above `UNHEARD_DBM`."""
    return np.where(centre > UNHEARD_DBM, (centre - UNHEARD_DBM) ** 2, 0.0)


def split_distance(scans: np.ndarray, centre: np.ndarray, charge: np.ndarray) -> np.ndarray:
    """Squared distance in two parts: over the APs a scan reports the usual one, and for every
    other AP `charge`, which holds one value per point and AP. With `charge_for_silence` it is the
    distance of KNN, with zeros the missing APs are ignored."""
    reported = np.isfinite(scans).astype(float)
    level = np.nan_to_num(scans, nan=0.0)
    over_reported = (
        (reported * level**2).sum(axis=1)[:, None]
        - 2 * (reported * level) @ centre.T
        + reported @ (centre**2).T
    )
    over_missing = charge.sum(axis=1)[None, :] - reported @ charge.T
    # readings are whole dBm, so exact ties are common. The expanded square leaves about 1e-9 of
    # noise; without rounding the noise would decide them
    return np.round(np.maximum(over_reported, 0) + over_missing, 6)


def points_and_means(
    map_xy: np.ndarray, map_dbm: np.ndarray, level: float = UNHEARD_DBM
) -> tuple[np.ndarray, np.ndarray]:
    """The points of a map and their mean scans, with `level` in place of an unheard AP."""
    points, member = survey_points(map_xy)
    return points, mean_per_point(with_level(map_dbm, level), member)
