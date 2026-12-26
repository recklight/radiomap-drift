"""UJIIndoorLoc (Torres-Sospedra et al. 2014): three university buildings, +100 = not heard.

The coordinates are Web Mercator, whose unit is not a metre on the ground: at the campus it is
0.766 m. Both axes are multiplied by that factor, taken at the mean y of the training scans.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ..radiomap import ScanTable, place_names

EARTH_RADIUS_M = 6_378_137.0


def read(folder: Path, only: dict) -> ScanTable:
    folder = folder / "UJIndoorLoc"
    parts = {"train": "trainingData.csv", "later": "validationData.csv"}
    table = pd.concat(
        [pd.read_csv(folder / file).assign(part=part) for part, file in parts.items()],
        ignore_index=True,
    )
    names = {"PHONEID": "phone", "BUILDINGID": "building", "FLOOR": "floor"}
    about = table[["part", *names]].rename(columns=names)
    xy = table[["LONGITUDE", "LATITUDE"]].to_numpy(np.float64)
    in_training = (about["part"] == "train").to_numpy()
    xy = xy * (1.0 / np.cosh(xy[in_training, 1].mean() / EARTH_RADIUS_M))
    heard = table.filter(regex="^WAP").to_numpy(np.float64)
    return ScanTable(xy, np.where(heard == 100, np.nan, heard), about.assign(place=place_names(xy)))
