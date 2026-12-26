"""One pair of phones of TUJI1 as four CSV files, and `radiomap-drift compare` on them.

    radiomap-drift download tuji_2023
    python examples/phone_pair.py S20 A12       # map from the first phone, scans from the second

The pool is what the second phone recorded at the map points, written without the positions. The
files are the task "S20 to A12" of the main comparison, so the KNN row repeats its KNN error in
outcomes/adaptation/errors_by_task.csv.
"""

import sys
from pathlib import Path

import pandas as pd

from radiomap_drift.cli import main
from radiomap_drift.surveys import Library

OUT = Path(__file__).parent / "out"


def files_for(mapped: str, used: str, data: str = "data") -> dict[str, str]:
    scans = Library(data).open("tuji_2023")
    table = pd.DataFrame(scans.dbm).add_prefix("ap")
    table.insert(0, "x", scans.xy[:, 0])
    table.insert(1, "y", scans.xy[:, 1])
    parts = {
        "map": ("train", mapped),
        "later": ("test", used),
        "pool": ("train", used),
        "before": ("test", mapped),
    }
    paths = {}
    for name, (part, phone) in parts.items():
        rows = table[(scans.about["part"] == part) & (scans.about["phone"] == phone)]
        if rows.empty:
            raise SystemExit(
                f"no phone {phone}; there are {', '.join(scans.about['phone'].unique())}"
            )
        rows = rows.drop(columns=["x", "y"]) if name == "pool" else rows
        paths[name] = str(OUT / f"{mapped}_{used}_{name}.csv")
        rows.to_csv(paths[name], index=False)
    return paths


if __name__ == "__main__":
    pair = sys.argv[1:3] if len(sys.argv) > 2 else ["S20", "A12"]
    OUT.mkdir(exist_ok=True)
    f = files_for(*pair)
    main(
        [
            "compare",
            f["map"],
            f["later"],
            "--pool",
            f["pool"],
            "--no-shift",
            f["before"],
            *sys.argv[3:],
        ]
    )
