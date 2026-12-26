"""Scans, radio maps, and how an access point (AP) that was not heard is written down.

A scan is one row of signal strengths in dBm with a column per AP. An AP the phone did not report
stays NaN until a method asks for a number, because the methods read a missing AP differently: KNN
puts `UNHEARD_DBM` there and charges the difference, the rules in `matching.reported_only` skip it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

UNHEARD_DBM = -110.0  # below every reading in the surveys I use


@dataclass
class ScanTable:
    """The scans of a survey, one row each in every member."""

    xy: np.ndarray  # metres
    dbm: np.ndarray  # NaN where the AP was not heard
    about: pd.DataFrame  # phone, floor, date, ...; at least `place`

    def __len__(self) -> int:
        return len(self.dbm)


@dataclass
class Task:
    """A map and the scans to be located on it. The true positions of those scans are left out on
    purpose: nothing that locates or adapts can look at them."""

    shift: str
    name: str
    map_xy: np.ndarray
    map_dbm: np.ndarray  # only the APs heard at least once while the map was surveyed
    pool_dbm: np.ndarray  # unlabelled scans after the shift, to adapt on
    test_dbm: np.ndarray
    no_shift_dbm: np.ndarray | None = None  # other scans under the conditions of the map
    source: str = ""  # tasks with the same map share it, and with it the trained networks
    facts: dict = field(default_factory=dict)


def with_level(dbm: np.ndarray, level: float = UNHEARD_DBM) -> np.ndarray:
    return np.where(np.isnan(dbm), level, dbm)


def silent(dbm: np.ndarray) -> np.ndarray:
    """Scans that report none of the APs of the map. No method can place them; they get the centre
    of the map."""
    return np.isnan(dbm).all(axis=1)


def survey_points(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The points of a map and, for each scan, the number of its point.

    Coordinates that agree to a millimetre are one point. Its position is the mean of the raw
    coordinates, so that no estimate can fall outside the map by a rounding error.
    """
    _, member = np.unique(np.round(xy, 3), axis=0, return_inverse=True)
    member = member.ravel()
    return mean_per_point(xy, member), member


def mean_per_point(values: np.ndarray, member: np.ndarray) -> np.ndarray:
    size = np.bincount(member)
    total = np.zeros((len(size), values.shape[1]))
    np.add.at(total, member, values)
    return total / size[:, None]


def place_names(xy: np.ndarray) -> np.ndarray:
    """Coordinates to a millimetre as text. The bootstrap draws places by this name."""
    return np.array([f"{x:.3f},{y:.3f}" for x, y in np.round(xy, 3)])
