"""Tampere crowdsourced set (Lohan et al. 2017): one building, five floors, many people's phones,
+100 = not heard. The floor of a scan is given by its height."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..radiomap import ScanTable, place_names


def read(folder: Path, only: dict) -> ScanTable:
    folder = folder / "FINGERPRINTING_DB"
    positions, signals, about = [], [], []
    for part, tag in (("train", "Training"), ("test", "Test")):
        where, heard = (
            pd.read_csv(folder / f"{tag}_{kind}_21Aug17.csv", header=None).to_numpy(np.float64)
            for kind in ("coordinates", "rss")
        )
        phone, date = (
            pd.read_csv(folder / f"{tag}_{kind}_21Aug17.csv", header=None, sep="\t")[0].astype(str)
            for kind in ("device", "date")
        )
        xy = where[:, :2]
        rows = {"part": part, "height": where[:, 2], "phone": phone, "day": date.str[:10]}
        positions.append(xy)
        signals.append(np.where(heard == 100, np.nan, heard))
        about.append(pd.DataFrame(rows).assign(place=place_names(xy)))
    return ScanTable(np.vstack(positions), np.vstack(signals), pd.concat(about, ignore_index=True))
