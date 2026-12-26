"""UMinho DSI v1.1.0 (Silva et al. 2022): the site surveys of one office building over two years.

Each survey is a folder named after its date. A line of `rssis.csv` lists only what was heard, as
`ap:dBm` pairs. `coords_info.csv` names the points of the survey. The archive also has continuous
recordings of fixed receivers, which I do not use.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ..radiomap import ScanTable


def read(folder: Path, only: dict) -> ScanTable:
    folder = folder / "UM_DSI_DB_v1.1.0_full" / "data"
    points = pd.read_csv(folder / "coords_info.csv", header=None, names=["name", "x", "y"])
    named = {(round(x, 3), round(y, 3)): str(name) for name, x, y in points.itertuples(index=False)}
    positions, heard, about = [], [], []
    for day in sorted(p for p in (folder / "site_surveys").iterdir() if p.is_dir()):
        where = np.loadtxt(day / "coordinates.csv", delimiter=",", ndmin=2)[:, :2]
        lines = (day / "rssis.csv").read_text(encoding="ascii").splitlines()
        if len(where) != len(lines):
            raise ValueError(f"{day.name}: {len(lines)} scans but {len(where)} positions")
        pairs = ([item.split(":") for item in line.split(",") if item] for line in lines)
        heard += [{ap: float(level) for ap, level in scan} for scan in pairs]
        place = [named[round(x, 3), round(y, 3)] for x, y in where]
        rows = pd.DataFrame({"date": day.name, "place": place})
        # every point has 20 scans per survey; the first ten and the last ten are used apart
        rows["half"] = np.where(rows.groupby("place").cumcount() < 10, "first", "second")
        positions.append(where)
        about.append(rows)
    aps = {ap: column for column, ap in enumerate(sorted(set().union(*heard)))}
    dbm = np.full((len(heard), len(aps)), np.nan)
    for row, scan in enumerate(heard):
        dbm[row, [aps[ap] for ap in scan]] = list(scan.values())
    return ScanTable(np.vstack(positions), dbm, pd.concat(about, ignore_index=True))
