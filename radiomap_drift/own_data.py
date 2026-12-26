"""How much has your own radio map aged, and what brings some of it back?

The input is CSV with one row per scan: two columns with the position in metres and one column per
AP with its level in dBm, empty where it was not heard. The methods, their settings, the choice of k
and the tests are those of the main comparison. Two things are simpler: all scans count as one task,
and the p-values are corrected over the methods of this one report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import runner
from .radiomap import UNHEARD_DBM, Task, place_names, silent
from .scenarios import unroll
from .scoring import PlaceDraws, add_verdicts, chances, distance, middle_95

DRAWS = 2000
FEWEST_PLACES = 10  # below that the bootstrap has too little to draw from
WHOLE_FILE = "all"  # the name of the floor if there is no floor column


@dataclass
class Layout:
    """Which columns are not APs, and how the files mark an AP that was not heard."""

    x: str = "x"
    y: str = "y"
    floor: str | None = None
    place: str | None = None
    unheard: float | None = None


@dataclass
class ScanFile:
    file: str
    xy: np.ndarray | None
    dbm: pd.DataFrame
    floor: np.ndarray
    place: np.ndarray | None

    def on(self, floor: str, aps: pd.Index) -> np.ndarray:
        """The scans of a floor with the given APs as columns; one the file lacks was not heard."""
        return self.dbm.reindex(columns=aps).to_numpy(np.float64)[self.floor == floor]


def read_sheet(path: str | Path, layout: Layout, located: bool = True) -> ScanFile:
    """Every column that `layout` does not name is an AP. A file of unlabelled scans
    (`located=False`) may do without positions, but not without the floor."""
    table = pd.read_csv(path)
    named = [layout.x, layout.y, layout.place, layout.floor]
    needed = [c for c in (named if located else named[3:]) if c is not None]
    missing = [c for c in needed if c not in table.columns]
    if missing:
        raise ValueError(f"{path}: there is no column {', '.join(missing)}")
    dbm = table.drop(columns=[c for c in named if c in table.columns])
    text = [c for c in dbm.columns if not pd.api.types.is_numeric_dtype(dbm[c])]
    if text or dbm.empty:
        problem = f"{', '.join(text[:5])} should hold numbers" if text else "no columns with levels"
        raise ValueError(f"{path}: {problem}")
    if layout.unheard is not None:
        dbm = dbm.mask(dbm == layout.unheard)
    _refuse_impossible_levels(path, dbm)
    floor = _floor_names(path, table[layout.floor]) if layout.floor else [WHOLE_FILE] * len(table)
    sheet = ScanFile(Path(path).name, None, dbm.astype(float), np.array(floor), None)
    if located:
        sheet.xy = table[[layout.x, layout.y]].to_numpy(np.float64)
        if np.isnan(sheet.xy).any():
            raise ValueError(f"{path}: a scan has no position")
        place = table[layout.place].astype(str) if layout.place else place_names(sheet.xy)
        # the same spot on two floors is two places
        sheet.place = np.array([f"{p}@{f}" for p, f in zip(place, sheet.floor)])
    return sheet


def _refuse_impossible_levels(path: str | Path, dbm: pd.DataFrame) -> None:
    """A mark for "not heard" or a column that is no AP would go into every distance unnoticed.
    0 dBm passes, because UJIIndoorLoc has it."""
    odd = (dbm > 0) | (dbm < UNHEARD_DBM)
    columns = list(dbm.columns[odd.any()])
    if columns:
        first = dbm.loc[odd[columns[0]], columns[0]].iloc[0]
        more = f" (and {len(columns) - 1} more columns)" if len(columns) > 1 else ""
        raise ValueError(
            f"{path}: {columns[0]} holds {first:g}{more}, but a level lies between "
            f"{UNHEARD_DBM:.0f} and 0 dBm. If that number means not heard, give it with --unheard; "
            f"take out a column that is not an AP"
        )


def _floor_names(path: str | Path, column: pd.Series) -> list[str]:
    """One file may write floor 1 as `1` and the next, with a gap in the column, as `1.0`."""
    if column.isna().any():
        raise ValueError(f"{path}: a scan has no floor")
    names = []
    for name, number in zip(column.astype(str), pd.to_numeric(column, errors="coerce")):
        whole = np.isfinite(number) and number == int(number)
        names.append(str(int(number)) if whole else name.strip())
    return names


@dataclass
class Drift:
    """What `compare` found."""

    table: pd.DataFrame  # one row per method
    cost: dict  # of the shift, for KNN
    facts: dict[str, dict]  # per floor
    files: dict[str, ScanFile]
    settings: dict
    left_out: list[tuple[str, str, int]]  # file, floor and rows
    errors: dict[str, np.ndarray] = field(default_factory=dict)


def _methods(networks: bool) -> tuple[dict, dict[str, str | None]]:
    """The methods the scenario files offer for this report, and what each is compared with."""
    functions, against = {}, {}
    for name in unroll.available():
        scenario = unroll.scenario(name)
        offered = {
            m: locator
            for m, locator in scenario.get("for_own_data", {}).items()
            if networks or not m.endswith("mlp")
        }
        against |= offered
        functions |= runner.methods_of({**scenario, "methods": {m: {} for m in offered}})
    return functions, against


def compare(
    mapped: ScanFile,
    scans: ScanFile,
    pool: ScanFile | None = None,
    no_shift: ScanFile | None = None,
    *,
    networks: bool = False,
    seeds: int = len(runner.SEEDS),
    margin: float = 0.5,
    draws: int = DRAWS,
    seed: int = 20261130,
) -> Drift:
    """Locates `scans` on the map with every method, floor by floor. Without a `pool` the methods
    adapt to `scans` themselves, whose positions they do not see."""
    methods, against = _methods(networks)
    runner.limit_threads(networks)
    trained = runner.Networks(runner.SEEDS[:seeds])
    floors = [f for f in sorted(set(mapped.floor)) if (scans.floor == f).any()]
    if not floors:
        raise ValueError(f"{mapped.file} and {scans.file} have no floor in common")
    files = {"map": mapped, "scans": scans, "pool": pool, "no shift": no_shift}
    _refuse_too_little(mapped, pool or scans, floors)
    errors: dict[str, list] = {m: [] for m in methods}
    before, facts = {}, {}
    for floor in floors:
        aps = mapped.dbm.columns[~silent(mapped.dbm[mapped.floor == floor].to_numpy().T)]
        here = {"map": mapped, "pool": pool or scans, "test": scans, "no_shift": no_shift}
        dbm = {f"{r}_dbm": s.on(floor, aps) for r, s in here.items() if s is not None}
        task = Task("own data", floor, mapped.xy[mapped.floor == floor], source=floor, **dbm)
        bench = runner.Workbench(task, trained)
        for m, positions in runner.place_all(bench, methods).items():
            error = distance(positions, scans.xy[scans.floor == floor])
            errors[m].append(error.mean(axis=0) if error.ndim == 2 else error)
        if no_shift is not None and len(task.no_shift_dbm):
            without = {"knn": runner.methods_of({"methods": {"knn": {"on": "no_shift"}}})["knn"]}
            positions = runner.place_all(bench, without)["knn"]
            before[floor] = distance(positions, no_shift.xy[no_shift.floor == floor])
        counts = {"aps": len(aps), "map": len(task.map_xy), "pool": len(task.pool_dbm)}
        unplaced = int(silent(task.test_dbm).sum())
        facts[floor] = {**bench.facts, **counts, "scans": len(task.test_dbm), "silent": unplaced}

    all_errors = {m: np.concatenate(e) for m, e in errors.items()}
    located = [scans] if no_shift is None else [scans, no_shift]
    places = {f: {p for s in located for p in s.place[s.floor == f]} for f in floors}
    bootstrap = PlaceDraws(places, seed, draws)
    where = np.concatenate([scans.place[scans.floor == f] for f in floors])
    return Drift(
        table=_with_verdicts(all_errors, bootstrap, where, against, margin),
        cost=_cost(all_errors["knn"], where, facts, before, no_shift, bootstrap),
        facts=facts,
        files=files,
        settings={"margin": margin, "draws": draws, "seed": seed, "seeds": seeds * networks},
        left_out=[
            (role, str(floor), int((s.floor == floor).sum()))
            for role, s in files.items()
            if s is not None
            for floor in sorted(set(s.floor) - set(floors))
        ],
        errors=all_errors,
    )


def _refuse_too_little(mapped: ScanFile, pool: ScanFile, floors: list[str]) -> None:
    for floor in floors:
        on = "" if floor == WHOLE_FILE else f" on floor {floor}"
        if len(set(mapped.place[mapped.floor == floor])) < 2:
            raise ValueError(f"{mapped.file} has a single point{on}, which is no map")
        scans = int((pool.floor == floor).sum())
        if scans < 2:
            raise ValueError(
                f"{pool.file} has {scans or 'no'} scan{'' if scans else 's'}{on} to adapt to; "
                f"CORAL needs at least 2 for a covariance"
            )


def _cost(after, where, facts, before, no_shift, bootstrap) -> dict:
    """KNN after the shift against KNN without one, over the floors that have both. If no floor
    has, the error at points held out of the map stands in, and then there is no interval."""
    if not before:
        held_out = [f["held_out_error_m"] for f in facts.values()]
        without = float(np.average(held_out, weights=[f["map"] for f in facts.values()]))
        return {"without_m": without, "with_m": after.mean(), "cost_m": after.mean() - without}
    of_floor = np.repeat(list(facts), [f["scans"] for f in facts.values()])
    both = np.isin(of_floor, list(before))
    after, where = after[both], where[both]
    place = np.concatenate([no_shift.place[no_shift.floor == f] for f in before])
    earlier = np.concatenate(list(before.values()))
    cost = {"without_m": earlier.mean(), "with_m": after.mean(), "floors": list(before)}
    cost["cost_m"] = after.mean() - earlier.mean()
    if min(len(set(where)), len(set(place))) >= FEWEST_PLACES:
        drawn = bootstrap.drawn_means(after, where) - bootstrap.drawn_means(earlier, place)
        cost |= middle_95(drawn)
    return cost


def _with_verdicts(errors, bootstrap, where, against, margin) -> pd.DataFrame:
    """With scans from too few places only the errors: an interval drawn from a handful of places
    is too narrow, and so the verdicts come too easily."""
    if len(set(where)) < FEWEST_PLACES:
        return pd.DataFrame([{"method": m, "mean_error_m": e.mean()} for m, e in errors.items()])
    drawn = {m: bootstrap.drawn_means(e, where) for m, e in errors.items()}
    rows, tested = [], []
    for m, e in errors.items():
        rows.append({"method": m, "mean_error_m": e.mean(), **middle_95(drawn[m])})
        locator = against[m]
        if locator is not None:
            d = drawn[m] - drawn[locator]
            ends = {f"difference_{end}": v for end, v in middle_95(d).items()}
            mean = {"difference_m": e.mean() - errors[locator].mean()}
            tested.append({"method": m, "against": locator, **mean, **ends, **chances(d, margin)})
    verdicts = add_verdicts(pd.DataFrame(tested).drop(columns="p_no_loss"))
    return pd.DataFrame(rows).merge(verdicts, on="method", how="left")


def report(found: Drift) -> str:
    """Everything `compare` found, as Markdown."""
    files = {role: s for role, s in found.files.items() if s is not None}
    lines = [
        "# How far this radio map has drifted",
        "",
        "| Scans | File | Rows | Used | Places |",
        "|---|---|---|---|---|",
    ]
    for role, s in files.items():
        used = np.isin(s.floor, list(found.facts))
        places = "" if s.place is None or role == "pool" else len(set(s.place[used]))
        lines.append(f"| {role} | {s.file} | {len(s.dbm)} | {used.sum()} | {places} |")
    if "pool" not in files:
        lines += ["", "There was no pool, so the methods adapted to the very scans they located."]
    lines += ["", f"An AP that was not heard counts as {UNHEARD_DBM:.0f} dBm."]
    full = [s.file for s in files.values() if s.dbm.notna().all(axis=None)]
    if full:
        lines[-1] += (
            f" In {', '.join(full)} every AP is heard in every scan. If the file writes a number "
            f"for a missing AP, give it with `--unheard`."
        )
    lines.append("")
    for floor, f in found.facts.items():
        name = "" if floor == WHOLE_FILE else f"Floor {floor}: "
        line = f"- {name}{f['aps']} APs on the map, k = {f['k_raw']} for KNN, "
        line += f"{f['scans']} scans to locate, {f['pool']} in the pool"
        if f["silent"]:
            line += f", {f['silent']} scans heard none of the APs and were put at the centre"
        lines.append(
            line + (", optimal transport did not converge" if "ot_not_converged" in f else "")
        )
    for role, floor, rows in found.left_out:
        why = "no scans to locate" if floor in files["map"].floor else "not on the map"
        lines.append(f"- Floor {floor}: {rows} rows of {role} left out, {why}")
    lines += ["", "## What the shift costs KNN", "", _cost_in_words(found)]
    return (
        "\n".join([*lines, "", "## What the methods make of it", "", *_methods_table(found)]) + "\n"
    )


def _cost_in_words(found: Drift) -> str:
    cost, ends = found.cost, "."
    where = "at points held out of the map, for want of scans without a shift,"
    if "floors" in cost:
        where = "on the scans without a shift"
        ends = ". There are too few places for an interval."
    if "low_95" in cost:
        ends = f" {_brackets(cost['low_95'], cost['high_95'])}."
    text = (
        f"The mean error is {cost['without_m']:.2f} m {where} and {cost['with_m']:.2f} m on the "
        f"later ones: {cost['cost_m']:+.2f} m{ends}"
    )
    floors = cost.get("floors", [])
    if 0 < len(floors) < len(found.facts):
        only = "floor {}, the only one" if len(floors) == 1 else "floors {}, the only ones"
        only = only.format(", ".join(floors))
        text = f"On {only} with scans without a shift: {text[0].lower()}{text[1:]}"
    return text


def _methods_table(found: Drift) -> list[str]:
    settings = found.settings
    seeds = f"The errors of the networks are means over {settings['seeds']} seeds."
    if "verdict" not in found.table:
        rows = [f"| {r.method} | {r.mean_error_m:.2f} |" for r in found.table.itertuples()]
        lines = ["| Method | Mean error (m) |", "|---|---|", *rows, ""]
        lines.append(
            f"The scans come from fewer than {FEWEST_PLACES} places. That is too little to say "
            f"which method is better, so there are no intervals and no verdicts."
        )
        return [*lines, seeds] if settings["seeds"] else lines
    lines = [
        "| Method | Mean error (m) | Against | Difference (m) | Verdict |",
        "|---|---|---|---|---|",
    ]
    for r in found.table.itertuples():
        row = f"| {r.method} | {r.mean_error_m:.2f} {_brackets(r.low_95, r.high_95)} |"
        if isinstance(r.against, str):
            ends = _brackets(r.difference_low_95, r.difference_high_95)
            row += f" {r.against} | {r.difference_m:+.2f} {ends} | {r.verdict} |"
        else:
            row += " | | |"
        lines.append(row)
    lines.append("")
    lines.append(
        f"Better and worse mean by more than {settings['margin']:g} m, equivalent means within "
        f"{settings['margin']:g} m, each at a Holm-corrected p below 0.05. The brackets are 95 % "
        f"intervals from {settings['draws']} bootstrap draws of places (seed {settings['seed']})."
    )
    return [*lines, seeds] if settings["seeds"] else lines


def _brackets(low: float, high: float) -> str:
    return f"[{low:.2f}, {high:.2f}]"
