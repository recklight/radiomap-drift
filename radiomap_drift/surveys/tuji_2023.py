"""TUJI1 (Klus et al. 2023): one office floor scanned with five phones, +100 = not heard.

The coordinate files hold x, y, three columns of zeros and the number of the phone;
`Device_labels.csv` has the names.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ..radiomap import ScanTable, place_names


def read(folder: Path, only: dict) -> ScanTable:
    folder = folder / "DATASET"
    phones = pd.read_csv(folder / "Device_labels.csv").set_index("Label")["Device"]
    positions, signals, about = [], [], []
    for part, tag in (("train", "training"), ("test", "testing")):
        where = np.loadtxt(folder / f"Coordinates_{tag}.csv", delimiter=",", ndmin=2)
        heard = np.loadtxt(folder / f"RSS_{tag}.csv", delimiter=",", ndmin=2)
        if len(where) != len(heard):
            raise ValueError(f"TUJI1, {tag}: {len(heard)} scans but {len(where)} positions")
        positions.append(where[:, :2])
        signals.append(np.where(heard == 100, np.nan, heard))
        about.append(pd.DataFrame({"part": part, "phone": phones.loc[where[:, 5]].to_numpy()}))
    xy = np.vstack(positions)
    rows = pd.concat(about, ignore_index=True)
    return ScanTable(xy, np.vstack(signals), rows.assign(place=place_names(xy)))
