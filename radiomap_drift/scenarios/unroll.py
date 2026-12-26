"""From a scenario file to single tasks.

A shift in a scenario file says which scans form the map, the pool, the test scans and, where there
are any, the scans without a shift. `for_each` lists what to repeat it over, and `$name` stands for
the value of that round. `tasks` gives what a method may see. The true positions of the scans come
from `answers`, which only the scoring calls.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from ..radiomap import ScanTable, Task, silent

HERE = Path(__file__).parent
ROLES = ("map", "pool", "test", "no_shift")


@dataclass
class Round:
    """One task as row masks into the scans of its survey."""

    name: str
    group: str | None  # the bootstrap draws places within a group (a floor)
    rows: dict[str, np.ndarray]
    source: str


@dataclass
class Answer:
    """Where the scans of a task were really taken."""

    group: str
    test_xy: np.ndarray
    test_place: np.ndarray
    no_shift_xy: np.ndarray | None
    no_shift_place: np.ndarray | None
    map_xy: np.ndarray
    about: pd.DataFrame  # of the test scans


def available() -> list[str]:
    return sorted(p.stem for p in HERE.glob("*.json"))


def scenario(name: str) -> dict:
    """A scenario file, with the shifts of another one put in where it says `shifts_from`."""
    if name not in available():
        raise ValueError(f"no scenario {name!r}; there are {', '.join(available())}")
    found = json.loads((HERE / f"{name}.json").read_text(encoding="utf-8"))
    if "shifts_from" in found:
        found["shifts"] = scenario(found["shifts_from"])["shifts"] | found.get("shifts", {})
    return found


def _values(spec, about: pd.DataFrame) -> list:
    if isinstance(spec, list):
        return spec
    if "values_of" in spec:
        columns = spec["values_of"]
        if isinstance(columns, str):
            return sorted(about[columns].unique().tolist())
        found = about[columns].drop_duplicates().sort_values(columns).to_dict("records")
        return [row for row in found if row not in spec.get("except", [])]
    return list(range(spec["from"], spec["to"] + 1))


def _fill_in(value, loop: dict):
    if isinstance(value, dict):
        return {key: _fill_in(v, loop) for key, v in value.items()}
    if isinstance(value, str) and value.startswith("$"):
        name, _, key = value[1:].partition(".")
        return loop[name][key] if key else loop[name]
    return value


def _rows_where(about: pd.DataFrame, wanted: dict) -> np.ndarray:
    rows = np.ones(len(about), dtype=bool)
    for column, value in wanted.items():
        reverse = isinstance(value, dict)
        value = value["not"] if reverse else value
        match = about[column].isin(value if isinstance(value, list) else [value]).to_numpy()
        rows &= ~match if reverse else match
    return rows


def rounds(shift: dict, about: pd.DataFrame) -> Iterator[Round]:
    loops = {name: _values(spec, about) for name, spec in shift["for_each"].items()}
    for values in product(*loops.values()):
        loop = dict(zip(loops, values))
        same = shift.get("skip_equal")
        if same and loop[same[0]] == loop[same[1]]:
            continue
        rows = {}
        for role in ROLES:
            wanted = shift.get(role)
            if isinstance(wanted, str):  # the pool can be the test scans themselves
                wanted = shift[wanted]
            if wanted is not None:
                rows[role] = _rows_where(about, _fill_in(wanted, loop))
        if any(rows[role].sum() < least for role, least in shift.get("at_least", {}).items()):
            continue
        empty = [role for role, mask in rows.items() if not mask.any()]
        name = shift["name"].format(**loop)
        if empty:
            raise ValueError(f"{name}: no scans for {', '.join(empty)}")
        group = shift["group"].format(**loop) if "group" in shift else None
        yield Round(name, group, rows, json.dumps(_fill_in(shift["map"], loop), default=str))


def tasks(name: str, shift: dict, scans: ScanTable) -> Iterator[Task]:
    for r in rounds(shift, scans.about):
        # an AP that nobody heard while the map was made cannot tell its points apart
        heard = ~silent(scans.dbm[r.rows["map"]].T)
        part = {role: scans.dbm[mask][:, heard] for role, mask in r.rows.items()}
        yield Task(
            shift=name,
            name=r.name,
            map_xy=scans.xy[r.rows["map"]],
            map_dbm=part["map"],
            pool_dbm=part["pool"],
            test_dbm=part["test"],
            no_shift_dbm=part.get("no_shift"),
            source=r.source,
            facts={
                "aps": int(heard.sum()),
                "scans": {role: int(mask.sum()) for role, mask in r.rows.items()},
                "silent_test_scans": int(silent(part["test"]).sum()),
            },
        )


def answers(shift: dict, scans: ScanTable) -> dict[str, Answer]:
    found = {}
    for r in rounds(shift, scans.about):
        test, other = r.rows["test"], r.rows.get("no_shift")
        found[r.name] = Answer(
            group=r.group or "all",
            test_xy=scans.xy[test],
            test_place=_places(scans, test, r.group),
            no_shift_xy=None if other is None else scans.xy[other],
            no_shift_place=None if other is None else _places(scans, other, r.group),
            map_xy=scans.xy[r.rows["map"]],
            about=scans.about[test].reset_index(drop=True),
        )
    return found


def _places(scans: ScanTable, rows: np.ndarray, group: str | None) -> np.ndarray:
    place = scans.about["place"].to_numpy()[rows]
    # the same coordinate on two floors is two places
    return place if group is None else np.array([f"{p}@{group}" for p in place])
