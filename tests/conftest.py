import numpy as np
import pandas as pd
import pytest

from radiomap_drift.radiomap import ScanTable, place_names


def made_up_scans(rng, points, aps, repeats, offset=0.0, weakest=-95.0, noise=2.0):
    """Levels fall with the distance to each AP; what is below `weakest` is not heard."""
    xy = np.repeat(points, repeats, axis=0)
    away = np.sqrt(((xy[:, None] - aps[None]) ** 2).sum(-1)) + 1
    dbm = -35 - 25 * np.log10(away) + rng.normal(0, noise, away.shape) + offset
    return xy, np.where(np.round(dbm) >= weakest, np.round(dbm), np.nan)


@pytest.fixture
def one_floor():
    """Map, pool and test scans of a 9 m x 6 m floor whose second phone hears nothing below -58."""
    rng = np.random.default_rng(3)
    x, y = np.meshgrid(np.arange(0, 9.1, 1.5), np.arange(0, 6.1, 1.5))
    points = np.column_stack([x.ravel(), y.ravel()])
    aps = rng.uniform([-1, -1], [10, 7], size=(12, 2))
    map_xy, map_dbm = made_up_scans(rng, points, aps, 6)
    _, pool = made_up_scans(rng, points, aps, 4, weakest=-58)
    test_xy, test = made_up_scans(rng, points, aps, 4, weakest=-58)
    return {
        "map_xy": map_xy,
        "map_dbm": map_dbm,
        "pool_dbm": pool,
        "test_dbm": test,
        "test_xy": test_xy,
    }


@pytest.fixture
def scans_of(one_floor):
    """The same floor with -110 dBm for an unheard AP, in the order the methods take it."""
    return [np.nan_to_num(one_floor[f"{part}_dbm"], nan=-110.0) for part in ("map", "pool", "test")]


@pytest.fixture
def two_phones(one_floor):
    """Two phones; the scans of Q are those of a phone that misses weak APs."""
    parts = [
        ("train", "P", "map"),
        ("train", "Q", "pool"),
        ("test", "Q", "test"),
        ("test", "P", "pool"),
    ]
    xy, dbm, about = [], [], []
    for part, phone, role in parts:
        xy.append(one_floor["map_xy"] if role == "map" else one_floor["test_xy"])
        dbm.append(one_floor["map_dbm" if role == "map" else f"{role}_dbm"])
        about.append(pd.DataFrame({"part": part, "phone": phone}, index=range(len(xy[-1]))))
    xy = np.vstack(xy)
    about = pd.concat(about, ignore_index=True).assign(place=place_names(xy))
    return ScanTable(xy, np.vstack(dbm), about)
