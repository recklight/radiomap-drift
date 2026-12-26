"""DLULIB (Nguyen-Huu et al. 2026): three library floors scanned with several phones.

The scripts that come with the data treat an empty cell as "not heard", and I first read the
workbooks that way. They have no empty cell: an AP that was not heard is written as -100 dBm.
`only={"unheard": [-100]}` reads it so; without it -100 is a reading like any other, which is how
the planned test was run (see docs/data.md).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from ..radiomap import ScanTable


def read(folder: Path, only: dict) -> ScanTable:
    tables = []
    for floor in (1, 2, 3):
        books = folder / "DATASET_DLULIB" / f"DLULIB_Floor_{floor}"
        for part, file in (
            ("train", f"Training_DLULIB_Floor{floor}_All_20.xlsx"),
            ("test", f"Testing_DLULIB_Floor{floor}.xlsx"),
        ):
            tables.append(pd.read_excel(books / file).assign(part=part, floor=floor))
    table = pd.concat(tables, ignore_index=True)
    about = pd.DataFrame(
        {
            "part": table["part"],
            "floor": table["floor"],
            "phone": table["Smartphones"].astype(str),
            "place": table["ID_RP"].astype(int).astype(str),
        }
    )
    about["crew"] = crews(about)
    aps = [c for c in table.columns if str(c).upper().startswith("AP")]
    heard = table[aps].to_numpy(np.float64)
    unheard = np.isin(heard, [100, *only.get("unheard", [])])
    return ScanTable(
        table[["X", "Y"]].to_numpy(np.float64), np.where(unheard, np.nan, heard), about
    )


def crews(about: pd.DataFrame) -> np.ndarray:
    """The phones of a floor did not all visit the same points. Phones that share a point in the
    training scans, directly or through a third phone, form a crew, and only a map of the same
    crew leaves the phone as the one thing that differs."""
    crew = np.empty(len(about), dtype=object)
    for floor, rows in about.groupby("floor"):
        training = rows[rows["part"] == "train"]
        phone, phones = pd.factorize(training["phone"], sort=True)
        place, places = pd.factorize(training["place"])
        size = len(phones) + len(places)
        links = coo_array((np.ones(len(phone)), (phone, len(phones) + place)), shape=(size, size))
        _, label = connected_components(links, directed=False)
        of_phone = {p: f"floor {floor}, crew {label[i]}" for i, p in enumerate(phones)}
        crew[rows.index] = rows["phone"].map(of_phone)
    return crew
