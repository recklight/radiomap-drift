"""Visibility-calibrated matching (VCM): what an AP that the scan does not report should cost.

KNN charges the whole difference to -110 dBm when a map point has an AP and the scan does not. That
is right if the two phones hear alike. A phone that misses weak APs pays for it at every point,
most of all at the right one. VCM estimates from unlabelled scans how likely this phone reports an
AP at a given level, and charges little for an absence this phone often produces. It never charges
more than KNN does. The definition with its constants is in docs/visibility-matching.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import numpy as np

from ..alignment import coral
from ..radiomap import UNHEARD_DBM, survey_points, with_level
from .nearest import average_nearest, points_and_means, split_distance

STEP_DB = 2.0
LEVELS = np.arange(UNHEARD_DBM, -8.0, STEP_DB)  # lower edges of the level bins
PRIOR_READINGS = 20.0  # added to every level bin
PRIOR_SCANS = 5.0  # added to every AP
USUAL_SPREAD_DB = 5.0  # if the map has no point with repeated scans


def rising_fit(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """The non-decreasing sequence closest to `values`: neighbours in the wrong order are merged
    into their weighted mean until none is left."""
    blocks: list[list[float]] = []  # mean, weight, length
    for value, weight in zip(values, weights):
        blocks.append([float(value), float(weight), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            mean_b, weight_b, length_b = blocks.pop()
            mean_a, weight_a, length_a = blocks.pop()
            blocks.append(
                [
                    (mean_a * weight_a + mean_b * weight_b) / (weight_a + weight_b),
                    weight_a + weight_b,
                    length_a + length_b,
                ]
            )
    return np.repeat([b[0] for b in blocks], [b[2] for b in blocks])


def bin_of(dbm: np.ndarray) -> np.ndarray:
    return np.clip(((dbm - LEVELS[0]) // STEP_DB).astype(int), 0, len(LEVELS) - 1)


@dataclass
class Hearing:
    """How the phone of the pool hears compared with the phone of the map."""

    by_level: np.ndarray  # share of the map's readings it also reports, per level bin
    by_ap: np.ndarray  # the same per AP
    expected_by_ap: np.ndarray  # what `by_level` alone would give for each AP
    ratio: float  # APs heard per scan, pool over map

    def probability(self, centre: np.ndarray, by_ap_only: bool = False) -> np.ndarray:
        """Per map point and AP: how likely this phone reports an AP of that mean level."""
        if by_ap_only:
            return np.broadcast_to(np.clip(self.by_ap, 0, 1), centre.shape)
        correction = np.divide(
            self.by_ap,
            self.expected_by_ap,
            out=np.ones_like(self.by_ap),
            where=self.expected_by_ap > 0,
        )
        return np.clip(self.by_level[bin_of(centre)] * correction, 0, 1)


def compare_hearing(map_dbm: np.ndarray, pool_dbm: np.ndarray) -> Hearing:
    """Needs no positions, only that map and pool cover about the same area. Both estimates are
    pulled towards the overall ratio, so that a bin or an AP with few readings decides little."""
    in_map, in_pool = np.isfinite(map_dbm), np.isfinite(pool_dbm)
    ratio = (in_pool.sum() / len(pool_dbm)) / max(in_map.sum() / len(map_dbm), 1e-6)
    bins = len(LEVELS)
    of_map = np.bincount(bin_of(map_dbm[in_map]), minlength=bins).astype(float)
    of_pool = np.bincount(bin_of(pool_dbm[in_pool]), minlength=bins).astype(float)
    # readings per bin if the pool's phone heard like the map's
    alike = len(pool_dbm) * of_map / len(map_dbm)
    share = (of_pool + PRIOR_READINGS * ratio) / (alike + PRIOR_READINGS)
    by_level = np.clip(rising_fit(share, alike + PRIOR_READINGS), 0, None)

    total = np.zeros(map_dbm.shape[1])
    np.add.at(total, np.nonzero(in_map)[1], by_level[bin_of(map_dbm[in_map])])
    count = in_map.sum(axis=0)
    expected = np.divide(total, count, out=np.full(len(total), ratio), where=count > 0)
    alike = len(pool_dbm) * in_map.mean(axis=0)
    by_ap = (in_pool.sum(axis=0) + PRIOR_SCANS * expected) / (alike + PRIOR_SCANS)
    return Hearing(by_level, by_ap, expected, float(ratio))


def spread(map_xy: np.ndarray, map_dbm: np.ndarray) -> dict[str, float]:
    """SD of repeated readings at one point, pooled over the APs that every scan of the point
    heard, and what it rests on."""
    _, member = survey_points(map_xy)
    squares, freedom, points = 0.0, 0, 0
    for point in range(member.max() + 1):
        scans = map_dbm[member == point]
        always = np.isfinite(scans).all(axis=0)
        if len(scans) < 2 or not always.any():
            continue
        level = scans[:, always]
        squares += ((level - level.mean(axis=0)) ** 2).sum()
        freedom += int((len(scans) - 1) * always.sum())
        points += 1
    sd = float(np.sqrt(squares / freedom)) if freedom else 0.0
    return {
        "spread_db": sd if sd > 0 else USUAL_SPREAD_DB,
        "spread_points": points,
        "spread_freedom": freedom,
    }


def charge(centre: np.ndarray, probability: np.ndarray, spread_db: float) -> np.ndarray:
    """-2 s^2 log(1 - p) for an AP reported with probability p, on the scale of a squared level
    difference with spread s, and at most what KNN charges."""
    most = (centre - UNHEARD_DBM) ** 2
    with np.errstate(divide="ignore"):  # p = 1 gives infinity, and then KNN's charge holds
        cost = np.minimum(-2 * spread_db**2 * np.log(np.clip(1 - probability, 0, 1)), most)
    return np.where(centre > UNHEARD_DBM, cost, 0.0)


def point_distances(map_xy, map_dbm, pool_dbm, scans, by_ap_only=False):
    """The points of the map, their mean scans and the VCM distance of every scan to them."""
    points, centre = points_and_means(map_xy, map_dbm)
    probability = compare_hearing(map_dbm, pool_dbm).probability(centre, by_ap_only)
    cost = charge(centre, probability, spread(map_xy, map_dbm)["spread_db"])
    return points, centre, split_distance(scans, centre, cost)


def locate(map_xy, map_dbm, pool_dbm, scans, k, by_ap_only=False, weighted=False) -> np.ndarray:
    points, _, squared = point_distances(map_xy, map_dbm, pool_dbm, scans, by_ap_only)
    return average_nearest(squared, points, k, weighted)


def fill_missing(map_xy, map_dbm, pool_dbm, scans, k) -> np.ndarray:
    """The scans with every missing AP set to the mean level at the k points nearest by VCM."""
    _, centre, squared = point_distances(map_xy, map_dbm, pool_dbm, scans)
    nearest = np.argsort(squared, axis=1, kind="stable")[:, :k]
    return np.where(np.isfinite(scans), scans, centre[nearest].mean(axis=1))


# ------------------------------------------------------------- as methods for the runner
def _inputs(bench, on: str, pool: str = "pool") -> tuple:
    return bench.map_xy, bench.heard("map"), bench.heard(pool), bench.heard(on), bench.k()


def vcm(bench, on: str, pool: str = "pool", **settings) -> np.ndarray:
    if pool == "pool":
        ratio = compare_hearing(bench.heard("map"), bench.heard("pool")).ratio
        bench.facts |= {"ratio": ratio, **spread(bench.map_xy, bench.heard("map"))}
    return locate(*_inputs(bench, on, pool), **settings)


def vcm_then_coral(bench, on: str) -> np.ndarray:
    """CORAL on scans whose missing APs were filled in by VCM."""
    pool, scans = (fill_missing(*_inputs(bench, which)) for which in ("pool", on))
    return bench.by_nearest(*coral.recolour(with_level(bench.heard("map")), pool, scans))


def vcm_or_coral(bench, on: str) -> np.ndarray:
    """VCM cannot do better than KNN when the new phone hears more APs than the map's. Then this
    takes `vcm_then_coral`, otherwise VCM."""
    ratio = compare_hearing(bench.heard("map"), bench.heard("pool")).ratio
    bench.facts["switched"] = ratio > 1
    return vcm_then_coral(bench, on) if ratio > 1 else vcm(bench, on)


METHODS = {
    "vcm": vcm,
    "vcm_share_only": partial(vcm, by_ap_only=True),
    "vcm_weighted": partial(vcm, weighted=True),
    "vcm_then_coral": vcm_then_coral,
    "vcm_or_coral": vcm_or_coral,
}
