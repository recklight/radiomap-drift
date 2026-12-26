"""`radiomap-drift compare` on made-up scans, to see what goes in and what comes out.

    python examples/made_up_shift.py

A floor of 10 m x 8 m with twelve APs whose level falls with the logarithm of the distance. The
later phone reads 8 dB less and squeezes its scale by 15 %, as a cheap phone may do. Both leave the
order of the APs in a scan as it is, so HEQ should win back most of the loss.
"""

from pathlib import Path

import numpy as np

from radiomap_drift.cli import main

OUT = Path(__file__).parent / "out"
rng = np.random.default_rng(1)
APS = rng.uniform([0, 0], [10, 8], size=(12, 2))
POINTS = [(x, y) for x in range(0, 11, 2) for y in range(0, 9, 2)]


def scan_file(name: str, scans_per_point: int, squeeze: float = 1.0, offset: float = 0.0) -> str:
    lines = ["x,y," + ",".join(f"ap{n}" for n in range(1, 13))]
    for x, y in POINTS * scans_per_point:
        metres = np.hypot(*(APS - [x, y]).T) + 1
        dbm = squeeze * (rng.normal(0, 3, 12) - 25 * np.log10(metres)) - 35 + offset
        # below -95 dBm the phone hears nothing, which is an empty cell
        lines.append(f"{x},{y}," + ",".join(f"{v:.0f}" if v > -95 else "" for v in dbm))
    path = OUT / f"{name}.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    mapped = scan_file("map", 8)
    before = scan_file("before", 3)
    later = scan_file("later", 3, squeeze=0.85, offset=-8)
    main(["compare", mapped, later, "--no-shift", before, "--draws", "1000"])
