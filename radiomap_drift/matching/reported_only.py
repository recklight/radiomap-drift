"""Matching rules that look only at the APs a scan reports.

`leave_out_missing` drops the APs the scan does not report. The other three also drop those the map
point never heard, and compare differences between APs, so that a constant offset between two
phones cancels: to the strongest AP (SSD, Hossain et al. 2013), between all pairs, or only the
order.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from ..radiomap import UNHEARD_DBM, survey_points
from .nearest import average_nearest, points_and_means, split_distance

FEWEST_SHARED = 3  # a point with fewer APs in common with the scan is not considered


def leave_out_missing(map_xy, map_dbm, scans, k, level=UNHEARD_DBM) -> np.ndarray:
    points, centre = points_and_means(map_xy, map_dbm, level)
    return average_nearest(split_distance(scans, centre, np.zeros_like(centre)), points, k)


def _means_when_heard(map_xy, map_dbm) -> tuple[np.ndarray, np.ndarray]:
    """Points and their means over the scans that heard the AP; NaN if none did."""
    points, member = survey_points(map_xy)
    heard = np.isfinite(map_dbm)
    count = np.zeros((len(points), map_dbm.shape[1]))
    total = np.zeros_like(count)
    np.add.at(count, member, heard.astype(float))
    np.add.at(total, member, np.where(heard, map_dbm, 0.0))
    return points, np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)


def by_differences(map_xy, map_dbm, scans, k, to_strongest: bool) -> np.ndarray:
    """Mean squared difference between scan and point after removing one offset per pair of them:
    the one at the strongest AP of the scan, or the mean one, which is the same as comparing all
    pairs of APs."""
    points, centre = _means_when_heard(map_xy, map_dbm)
    in_scan, in_point = np.isfinite(scans).astype(float), np.isfinite(centre).astype(float)
    level, mean = np.nan_to_num(scans, nan=0.0), np.nan_to_num(centre, nan=0.0)
    shared = in_scan @ in_point.T
    # sums over the shared APs of the residual (scan minus point) and of its square
    squares = (
        in_scan * level**2 @ in_point.T
        - 2 * (in_scan * level) @ (in_point * mean).T
        + in_scan @ (in_point * mean**2).T
    )
    plain = (in_scan * level) @ in_point.T - in_scan @ (in_point * mean).T
    if to_strongest:
        strongest = np.argmax(np.where(in_scan > 0, scans, -np.inf), axis=1)
        offset = level[np.arange(len(scans)), strongest][:, None] - mean[:, strongest].T
        squares = squares - 2 * offset * plain + shared * offset**2
        distance = squares / np.maximum(shared - 1, 1)
        distance = np.where(in_point[:, strongest].T > 0, distance, np.inf)
    else:
        distance = (squares - plain**2 / np.maximum(shared, 1)) / np.maximum(shared - 1, 1)
    return _nearest_considered(distance, shared, points, map_xy, k)


def by_rank_correlation(map_xy, map_dbm, scans, k) -> np.ndarray:
    """One minus Spearman's rank correlation over the shared APs."""
    points, centre = _means_when_heard(map_xy, map_dbm)
    in_scan, in_point = np.isfinite(scans), np.isfinite(centre)
    distance = np.empty((len(scans), len(points)))
    for start in range(0, len(scans), 32):  # every scan against every point, so in portions
        some = slice(start, start + 32)
        shared = in_scan[some, None, :] & in_point[None]
        a = _centred_ranks(np.where(shared, np.nan_to_num(scans[some])[:, None, :], np.nan))
        b = _centred_ranks(np.where(shared, centre[None], np.nan))
        size = np.sqrt(np.nansum(a**2, axis=-1) * np.nansum(b**2, axis=-1))
        product = np.nansum(a * b, axis=-1)
        related = np.divide(product, size, out=np.zeros_like(product), where=size > 0)
        distance[some] = 1 - related
    count = in_scan.astype(float) @ in_point.astype(float).T
    return _nearest_considered(distance, count, points, map_xy, k)


def _centred_ranks(values: np.ndarray) -> np.ndarray:
    # an unshared AP goes last as +inf, where it cannot move the ranks of the others
    ranks = rankdata(np.where(np.isnan(values), np.inf, values), axis=-1, method="average")
    ranks = np.where(np.isnan(values), np.nan, ranks)
    shared = np.isfinite(ranks).sum(axis=-1, keepdims=True)
    return ranks - np.nansum(ranks, axis=-1, keepdims=True) / np.maximum(shared, 1)


def _nearest_considered(distance, shared, points, map_xy, k) -> np.ndarray:
    """Average of the k nearest points that share enough APs, of fewer if there are fewer, and the
    centre of the map if there is none."""
    distance = np.where(shared >= FEWEST_SHARED, distance, np.inf)
    nearest = np.argsort(distance, axis=1, kind="stable")[:, : min(k, len(points))]
    usable = np.isfinite(np.take_along_axis(distance, nearest, axis=1))
    count = usable.sum(axis=1)[:, None]
    total = (points[nearest] * usable[..., None]).sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), map_xy.mean(axis=0))
