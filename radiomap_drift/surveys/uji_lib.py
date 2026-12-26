"""UJI LIB v2.2 (Mendoza-Silva et al. 2020): two library floors over 25 months, +100 = not heard.

`db/<month>/` has one group of files per data collection (trn01, tst01, ...): signals, coordinates,
times and ten-digit scan numbers. In month 25 a Galaxy A5 repeated the collections of the
Galaxy S3; those files are trn02 and tst06 to tst10.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ..radiomap import ScanTable, place_names


def read(folder: Path, only: dict) -> ScanTable:
    positions, signals, about = [], [], []
    for path in sorted((folder / "db").glob("*/*rss.csv")):
        month, file = int(path.parent.name), path.name[:5]
        second_phone = month == 25 and (file == "trn02" or file in SECOND_PHONE_TESTS)
        same = {"month": month, "file": file, "phone": "A5" if second_phone else "S3"}
        if any(value not in only.get(column, [value]) for column, value in same.items()):
            continue
        heard = np.loadtxt(path, delimiter=",", ndmin=2)
        where = np.loadtxt(path.with_name(f"{file}crd.csv"), delimiter=",", ndmin=2)
        number = np.loadtxt(
            path.with_name(f"{file}ids.csv"), delimiter=",", dtype=np.int64, ndmin=1
        )
        if not len(heard) == len(where) == len(number):
            raise ValueError(f"{path}: the signal, coordinate and number files differ in length")
        xy, floor = where[:, :2], where[:, 2].astype(int)
        point = number // 100 % 1000
        faces = facings(file, floor, place_names(xy), point)
        about.append(pd.DataFrame({**same, "floor": floor, "faces": faces}))
        positions.append(xy)
        signals.append(np.where(heard == 100, np.nan, heard))
    if not signals:
        raise ValueError(f"no scans under {folder / 'db'} match {only}")
    xy = np.vstack(positions)
    widest = max(s.shape[1] for s in signals)
    dbm = np.full((len(xy), widest), np.nan)
    row = 0
    for block in signals:
        dbm[row : row + len(block), : block.shape[1]] = block
        row += len(block)
    rows = pd.concat(about, ignore_index=True)
    return ScanTable(xy, dbm, rows.assign(place=place_names(xy)))


SECOND_PHONE_TESTS = tuple(f"tst{n:02d}" for n in range(6, 11))


def facings(file: str, floor: np.ndarray, place: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Which way the phone faced, scan by scan, within one collection.

    The files do not say it. The data paper does: a point is a position with a facing, and each
    floor was walked facing one way first and the other way afterwards. So the first visit to a
    coordinate faces "up" and the second "down". Tests 04 and 05, and 09 and 10 that repeat them,
    face left and right.
    """
    visit = pd.DataFrame({"floor": floor, "place": place, "point": point})
    visit = visit.groupby(["floor", "place"])["point"].rank(method="dense")
    first, second = ("left", "right") if file[:3] == "tst" and int(file[3:]) % 5 in (4, 0) else UP
    return visit.map({1.0: first, 2.0: second}).fillna("unknown").to_numpy()


UP = ("up", "down")
