"""Checks that take the result of a scenario apart: other margins, other places, other pools.

A scenario file lists its checks under `checks`. Each is a function of a `Desk` and of the settings
in the file and gives one table. Two of them, `tuning` and `pool_cuts`, need positions of their
own, which `make_runs` stores first.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cached_property
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from . import runner, scoring
from .matching import nearest, reported_only
from .radiomap import silent, with_level
from .scenarios import unroll
from .scoring import ShiftErrors, distance, middle_95
from .surveys import Library

SAME_PLACE_M = 1e-3


class Desk:
    """What the checks of one scenario work on."""

    def __init__(self, name: str, runs: Path, library: Library, say: Callable = print):
        self.name, self.runs, self.library, self.say = name, runs, library, say
        self.scenario = unroll.scenario(name)
        self.base = self.scenario.get("scores_of", name)
        self.rules = unroll.scenario(self.base)["scoring"]
        self._scored: dict[str, ShiftErrors] = {}

    def shift(self, shift: str) -> ShiftErrors:
        if shift not in self._scored:
            self._scored[shift] = scoring.gather(self.base, shift, self.runs, self.library)
        return self._scored[shift]

    @cached_property
    def shifts(self) -> dict[str, ShiftErrors]:
        return {shift: self.shift(shift) for shift in self.scenario["shifts"]}

    def open_survey(self, shift: str):
        config = self.scenario["shifts"][shift]
        return config, self.library.open(config["survey"], config.get("only"))

    def folder(self, check: str, shift: str) -> Path:
        return self.runs / self.name / check / shift

    def benches(self, check: str, shift: str):
        """The tasks of a shift that have no stored positions for this check yet. The networks are
        trained as in the scored run, whose choice of training is read from its facts."""
        config, scans = self.open_survey(shift)
        networks = runner.Networks()
        for task in unroll.tasks(shift, config, scans):
            if (self.folder(check, shift) / f"{runner.file_stem(task.name)}.npz").exists():
                continue
            _, facts = runner.read_back(self.runs / self.base / shift, task.name)
            chosen = facts["training"]["raw"]
            networks.known[facts["source"], "raw"] = chosen
            yield runner.Workbench(task, networks)

    def keep(self, check: str, shift: str, bench, found: dict) -> None:
        runner.store(self.folder(check, shift), bench.task, found, bench.facts)
        self.say(f"{check}, {shift}: {bench.task.name}")


# --------------------------------------------------------------------------- the main answers again
def other_margins(desk: Desk, margins_m: list[float]) -> pd.DataFrame:
    """Which methods beat their own locator in every shift, by margins other than 0.5 m."""
    own = desk.rules["against_own_locator"]
    keep = ["margin_m", "method", "shift", "p_better", "largest_p", "largest_p_holm", "everywhere"]
    parts = [scoring.gains_everywhere(desk.shifts, own, m).assign(margin_m=m) for m in margins_m]
    return pd.concat(parts, ignore_index=True)[keep]


def in_squares(scored: ShiftErrors, size_m: float) -> tuple[ShiftErrors, int]:
    """The same errors with the places of a floor merged into squares, and how many squares the
    floor with the fewest has. The grid starts at the smallest x and y of the floor."""
    corner: dict[str, np.ndarray] = {}
    for a in scored.answers.values():
        lowest = _millimetres(np.vstack([a.test_xy, a.no_shift_xy])).min(axis=0)
        corner[a.group] = np.minimum(corner.get(a.group, lowest), lowest)

    def cell_names(xy, group):
        # whole millimetres, so that a place on an edge is not moved by a rounding error
        cell = (_millimetres(xy) - corner[group]) // round(size_m * 1000)
        return np.array([f"{i},{j}@{group}" for i, j in cell])

    answers = {
        task: replace(
            a,
            test_place=cell_names(a.test_xy, a.group),
            no_shift_place=cell_names(a.no_shift_xy, a.group),
        )
        for task, a in scored.answers.items()
    }
    merged = ShiftErrors(scored.errors, answers, scored.rules, scored.facts)
    of_group = pd.Series(list(merged.draws.column)).str.partition("@")[2]
    return merged, int(of_group.value_counts().min())


def _millimetres(xy: np.ndarray) -> np.ndarray:
    return np.rint(xy * 1000).astype(int)


def neighbours_together(desk: Desk, sizes_m: list[float]) -> pd.DataFrame:
    """Neighbouring places have similar errors, so drawing them one by one may give intervals that
    are too narrow. Here all places of a square are drawn together."""
    rules, tables = desk.rules, []
    for size in sizes_m:
        merged = {shift: in_squares(s, size) for shift, s in desk.shifts.items()}
        scored = {shift: s for shift, (s, _) in merged.items()}
        heq = scoring.compared(scored, list(rules["against_heq"].items()), rules["margin_m"])
        own = scoring.gains_everywhere(scored, rules["against_own_locator"], rules["margin_m"])
        both = [heq.assign(comparison="against_heq"), own.assign(comparison="against_own_locator")]
        table = pd.concat(both, ignore_index=True).assign(square_m=size)
        table["fewest_squares_on_a_floor"] = table["shift"].map(
            {k: n for k, (_, n) in merged.items()}
        )
        tables.append(table)
    head = ["square_m", "comparison", "shift", "fewest_squares_on_a_floor", "method"]
    return pd.concat(tables, ignore_index=True)[
        [*head, "difference_m", "low_95", "high_95", "verdict"]
    ]


def bootstrap_seeds(desk: Desk, sizes_m: list[float], seeds: list[dict]) -> pd.DataFrame:
    """How often each verdict against HEQ comes out with other seeds of the bootstrap. Size 0 draws
    single places, as the main tables do."""
    numbers = [n for span in seeds for n in range(span["from"], span["to"] + 1)]
    rules, rows = desk.rules, []
    for size in sizes_m:
        base = {k: in_squares(s, size)[0] if size else s for k, s in desk.shifts.items()}
        found = []
        for seed in numbers:
            again = {
                k: ShiftErrors(s.errors, s.answers, {**s.rules, "seed": seed})
                for k, s in base.items()
            }
            found.append(
                scoring.compared(again, list(rules["against_heq"].items()), rules["margin_m"])
            )
        counted = pd.concat(found).groupby(["shift", "method"], sort=False)["verdict"]
        for (shift, method), count in counted.value_counts().unstack(fill_value=0).iterrows():
            words = ("better", "worse", "equivalent", "inconclusive")
            verdicts = {w: int(count.get(w, 0)) for w in words}
            rows.append(
                {
                    "square_m": size,
                    "shift": shift,
                    "method": method,
                    "seeds": len(numbers),
                    **verdicts,
                }
            )
    return pd.DataFrame(rows)


def zscore_instead(desk: Desk, pairs: list[list[str]]) -> pd.DataFrame:
    """Standardizing each scan instead of HEQ. I had seen it on part of these data before the plan
    was fixed, so its p-values are not corrected and it gets no verdict."""
    table = scoring.compared(desk.shifts, [tuple(p) for p in pairs], desk.rules["margin_m"])
    return table[
        ["shift", "method", "reference", "difference_m", "low_95", "high_95"]
        + ["p_better", "p_worse", "p_equivalent"]
    ]


def one_phone_as_target(desk: Desk, shift: str, phone: str, methods: list[str]) -> pd.DataFrame:
    s = desk.shift(shift)
    to_phone = np.array([task.endswith(f"to {phone}") for task in s.tasks])
    rows = []
    for target, tasks in ((phone, to_phone), ("the others", ~to_phone)):
        means = {m: float(s.per_task(m)[0][tasks].mean()) for m in methods}
        rows.append({"used": target, "tasks": int(tasks.sum()), **means})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------- tuning
def _variants(grid: dict, not_a_candidate: dict) -> dict[str, dict]:
    """Name of the variant -> its entry as in a scenario file."""
    found = {}
    for part in (grid, not_a_candidate):
        for method, variants in part.items():
            for name, settings in variants.items():
                found[f"{method}, {name}"] = {"use": method, **settings}
    return found


def run_tuning(desk: Desk, grid: dict, not_a_candidate: dict) -> None:
    methods = runner.methods_of({"methods": _variants(grid, not_a_candidate)})
    for shift in desk.scenario["shifts"]:
        for bench in desk.benches("tuning", shift):
            desk.keep("tuning", shift, bench, runner.place_all(bench, methods))


def tuning(desk: Desk, grid: dict, not_a_candidate: dict) -> pd.DataFrame:
    """A small grid around the default parameters, and the best of each method picked with the
    test labels, which nobody has in practice. It shows how much the defaults could have cost."""
    margin, own, rows = desk.rules["margin_m"], desk.rules["against_own_locator"], []
    for shift, plain in desk.shifts.items():
        errors = {}
        for task, a in plain.answers.items():
            found, _ = runner.read_back(desk.folder("tuning", shift), task)
            errors[task] = {m: distance(xy, a.test_xy) for m, xy in found.items()}
        both = {task: plain.errors[task] | errors[task] for task in plain.tasks}
        s = ShiftErrors(both, plain.answers, plain.rules)
        table = scoring.mean_errors({shift: s}).set_index("method")
        table["sd_over_seeds_m"] = scoring.typical_errors({shift: s})["sd_over_seeds_m"].to_numpy()
        for method, variants in grid.items():
            candidates = [method, *(f"{method}, {v}" for v in variants)]
            best = min(candidates, key=s.mean)  # the default wins a tie
            others = [f"{method}, {v}" for v in not_a_candidate.get(method, {})]
            for name in candidates + others:
                d = s.minus(name, own[method])
                rows.append(
                    {
                        "shift": shift,
                        "method": method,
                        "parameters": name.partition(", ")[2] or "default",
                        **table.loc[name, ["mean_error_m", "low_95", "high_95"]],
                        "sd_over_seeds_m": table.loc[name, "sd_over_seeds_m"],
                        "best_on_test_labels": name == best,
                        "own_locator": own[method],
                        "difference_m": d.mean,
                        "difference_low_95": middle_95(d.draws)["low_95"],
                        "difference_high_95": middle_95(d.draws)["high_95"],
                        "p_better": scoring.chances(d.draws, margin)["p_better"],
                    }
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------- pool cuts
def _cuts(points: dict[str, np.ndarray], random_cuts: int) -> dict[str, dict[str, np.ndarray]]:
    """Ways to cut the points of each floor into two halves: at random, and across the longer side
    of the area. cut -> floor -> 0 or 1 per point."""

    def halved(order):
        half = np.ones(len(order), dtype=int)
        half[order[: len(order) // 2]] = 0
        return half

    cuts: dict = {}
    for number in range(random_cuts):
        rng = np.random.default_rng(number)
        cuts[f"random {number}"] = {
            g: halved(rng.permutation(len(points[g]))) for g in sorted(points)
        }
    cuts["side to side"] = {}
    for group, xy in points.items():
        longer = int(np.argmax(np.ptp(xy, axis=0)))
        cuts["side to side"][group] = halved(np.lexsort((xy[:, 1 - longer], xy[:, longer])))
    return cuts


def _to_nearest(xy: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Distances between scans and points, both to the millimetre."""
    return distance(np.round(xy, 3)[:, None], np.round(points, 3)[None])


def _half_of(xy: np.ndarray, points: np.ndarray, half: np.ndarray) -> np.ndarray:
    """The half of the nearest map point; -1 if equally near points lie in both halves."""
    away = _to_nearest(xy, points)
    near = away < away.min(axis=1, keepdims=True) + SAME_PLACE_M
    first, second = (near[:, half == h].any(axis=1) for h in (0, 1))
    return np.where(first & second, -1, second.astype(int))


def _areas(desk: Desk, shift: str, random_cuts: int):
    """The points of the maps per floor, their cuts, and the pool positions per task."""
    config, scans = desk.open_survey(shift)
    seen: dict[str, list] = {}
    pool_xy, group_of = {}, {}
    for r in unroll.rounds(config, scans.about):
        group_of[r.name] = r.group or "all"
        pool_xy[r.name] = scans.xy[r.rows["pool"]]
        seen.setdefault(group_of[r.name], []).append(np.round(scans.xy[r.rows["map"]], 3) + 0.0)
    points = {g: np.unique(np.vstack(xy), axis=0) for g, xy in seen.items()}
    return points, _cuts(points, random_cuts), pool_xy, group_of


def run_pool_cuts(desk: Desk, shifts, methods, random_cuts, late) -> None:
    chosen = runner.methods_of({"methods": {m: {} for m in methods}})
    for shift in shifts:
        points, cuts, pool_xy, group_of = _areas(desk, shift, random_cuts)
        for bench in desk.benches("pool_cuts", shift):
            task, found = bench.task, {}
            group = group_of[task.name]
            for cut, halves in cuts.items():
                side = _half_of(pool_xy[task.name], points[group], halves[group])
                for h in (0, 1):
                    part = runner.Workbench(
                        replace(task, pool_dbm=task.pool_dbm[side == h]), bench.networks
                    )
                    placed = runner.place_all(part, chosen)
                    found |= {f"{m}, {cut}, {h}": xy for m, xy in placed.items()}
            desk.keep("pool_cuts", shift, bench, found)


def pool_cuts(desk: Desk, shifts, methods, random_cuts, late) -> pd.DataFrame:
    """Does adaptation still help a scan when the pool has nothing from its own half of the area?
    In both libraries of scans the pool otherwise covers the very places of the test scans."""
    tables = []
    for shift in shifts:
        plain = desk.shift(shift)
        points, cuts, _, _ = _areas(desk, shift, random_cuts)
        errors, on_map = {}, {}
        for task, a in plain.answers.items():
            found, _ = runner.read_back(desk.folder("pool_cuts", shift), task)
            errors[task] = plain.errors[task] | _by_side(found, a, points[a.group], cuts, methods)
            on_map[task] = _to_nearest(a.test_xy, points[a.group]).min(axis=1) < SAME_PLACE_M
        parts = {"all": (plain.tasks, None)}
        if shift in late:
            early = [t for t in plain.tasks if t not in late[shift]]
            parts |= {"2019": (early, None), "after 2019": (late[shift], None)}
        else:
            between = {t: ~on for t, on in on_map.items()}
            parts |= {"at a map point": (plain.tasks, on_map)}
            parts |= {"between map points": (plain.tasks, between)}
        for part, (tasks, inside) in parts.items():
            for cut in ("random", "side to side"):
                rows = _pool_rows(plain, errors, tasks, inside, cut, methods)
                tables.append(pd.DataFrame(rows).assign(shift=shift, part=part, cut=cut))
    table = pd.concat(tables, ignore_index=True)
    head = ["shift", "part", "cut", "method", "reference", "tasks", "scans", "scans_left_out"]
    return table[[*head, "pool", "difference_m", "low_95", "high_95", "reading"]]


def _by_side(found, answer, points, cuts, methods) -> dict[str, np.ndarray]:
    """Error of each test scan with the pool of its own half and with that of the other half. A
    scan between two halves counts for neither (NaN). "random" is the mean over the random cuts."""
    out: dict = {}
    for m in methods:
        for cut, halves in cuts.items():
            half = _half_of(answer.test_xy, points, halves[answer.group])
            each = np.stack(
                [
                    np.atleast_2d(distance(found[f"{m}, {cut}, {h}"], answer.test_xy)).mean(axis=0)
                    for h in (0, 1)
                ]
            )
            row = np.arange(len(half))
            for side, h in (("own half", half), ("other half", 1 - half)):
                out[f"{m}, {cut}, {side}"] = np.where(half < 0, np.nan, each[np.clip(h, 0, 1), row])
        for side in ("own half", "other half"):
            stack = np.stack([out[f"{m}, {c}, {side}"] for c in cuts if c.startswith("random")])
            valid = np.isfinite(stack).sum(axis=0)
            total = np.where(np.isfinite(stack), stack, 0.0).sum(axis=0)
            out[f"{m}, random, {side}"] = np.where(valid > 0, total / np.maximum(valid, 1), np.nan)
    return out


def _pool_rows(plain: ShiftErrors, errors, tasks, inside, cut, methods) -> list[dict]:
    first = next(iter(methods))
    counted, left_out = {}, 0
    for t in tasks:
        belongs = (
            np.ones(len(plain.answers[t].test_xy), dtype=bool) if inside is None else inside[t]
        )
        has_half = np.isfinite(errors[t][f"{first}, {cut}, own half"])
        counted[t] = belongs & has_half
        left_out += int((belongs & ~has_half).sum())

    def over(name):
        each = [errors[t][name] for t in tasks]
        each = [(e.mean(axis=0) if e.ndim == 2 else e)[counted[t]] for t, e in zip(tasks, each)]
        places = [plain.answers[t].test_place[counted[t]] for t in tasks]
        draws = [plain.draws.drawn_means(e, p) for e, p in zip(each, places)]
        return float(np.mean([e.mean() for e in each])), np.nanmean(np.vstack(draws), axis=0)

    rows = []
    for m, reference in methods.items():
        base = over(reference)
        whole, own, other = (
            over(n) for n in (m, f"{m}, {cut}, own half", f"{m}, {cut}, other half")
        )
        head = {"method": m, "reference": reference, "tasks": len(tasks)}
        head |= {"scans": int(sum(c.sum() for c in counted.values())), "scans_left_out": left_out}
        pairs = (
            ("whole", whole, base),
            ("own half", own, base),
            ("other half", other, base),
            ("other minus own half", other, own),
        )
        for pool, a, b in pairs:
            rows.append(
                {**head, "pool": pool, "difference_m": a[0] - b[0], **middle_95(a[1] - b[1])}
            )
        rows[-2]["reading"] = _read_cut(
            rows[-3], rows[-2], plain.rules["margin_m"], inside, tasks, plain
        )
    return rows


def _read_cut(own: dict, other: dict, margin: float, inside, tasks, plain) -> str:
    """Written down before the run, for all scans of a shift only: if the gain is past the margin
    with the pool of the own half, is it still past it with the other half?"""
    if inside is not None or len(tasks) < len(plain.tasks):
        return ""
    if own["high_95"] >= -margin:
        return "not judged"
    if other["high_95"] < -margin:
        return "still there"
    return "gone" if other["low_95"] > -margin else "cannot tell"


# ------------------------------------------------------------------------------ the data itself
def distances_to_map(desk: Desk) -> pd.DataFrame:
    """How far the test scans are from the points of the map and of the pool."""
    rows = []
    for shift in desk.scenario["shifts"]:
        config, scans = desk.open_survey(shift)
        spacing, test_points, away = [], [], {"map": [], "pool": []}
        count = 0
        for r in unroll.rounds(config, scans.about):
            points = {role: _cloud(scans.xy[mask]) for role, mask in r.rows.items()}
            between = _to_nearest(points["map"], points["map"])
            np.fill_diagonal(between, np.inf)
            spacing.append(np.median(between.min(axis=1)))
            test_points.append(len(points["test"]))
            for role, found in away.items():
                found.append(_to_nearest(scans.xy[r.rows["test"]], points[role]).min(axis=1))
            count += int(r.rows["test"].sum())
        row = {"shift": shift, "tasks": len(spacing), "test_scans": count}
        row |= {"test_places_min": min(test_points), "test_places_max": max(test_points)}
        row["map_spacing_m"] = float(np.median(spacing))
        for role, found in away.items():
            d = np.concatenate(found)
            off = d >= SAME_PLACE_M
            row[f"scans_at_a_{role}_point"] = int((~off).sum())
            row[f"median_to_{role}_m"] = float(np.median(d))
            row[f"largest_to_{role}_m"] = float(d.max())
            row[f"smallest_off_{role}_m"] = float(d[off].min()) if off.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _cloud(xy: np.ndarray) -> np.ndarray:
    return np.unique(np.round(xy, 3) + 0.0, axis=0)


def unheard_level(desk: Desk, shift: str, phone: str, levels_dbm: list[float]) -> pd.DataFrame:
    """KNN and matching on the reported APs with other levels in place of an unheard AP. The first
    level is the one used everywhere else."""
    config, scans = desk.open_survey(shift)
    answers = unroll.answers(config, scans)
    errors = {}
    for task in unroll.tasks(shift, config, scans):
        centre, unplaced = task.map_xy.mean(axis=0), silent(task.test_dbm)
        errors[task.name] = {}
        for level in levels_dbm:
            filled = with_level(task.map_dbm, level)
            k, _ = nearest.best_k(task.map_xy, filled)
            found = {
                "knn": nearest.locate(task.map_xy, filled, with_level(task.test_dbm, level), k),
                "reported_only": reported_only.leave_out_missing(
                    task.map_xy, task.map_dbm, task.test_dbm, k, level
                ),
            }
            for m, xy in found.items():
                xy[unplaced] = centre
                errors[task.name][f"{m} {level}"] = distance(xy, answers[task.name].test_xy)
    s = ShiftErrors(errors, answers, desk.rules)
    to_phone = np.array([task.endswith(f"to {phone}") for task in s.tasks])
    rows = []
    for level in levels_dbm:
        for name, method, reference in (
            ("reported_only against knn", f"reported_only {level}", f"knn {level}"),
            ("knn against knn at the first level", f"knn {level}", f"knn {levels_dbm[0]}"),
        ):
            d = s.minus(method, reference)
            row = {"unheard_dbm": level, "comparison": name, "knn_m": s.mean(f"knn {level}")}
            row |= d.as_row() | {f"to_{phone}_m": float(d.per_task[to_phone].mean())}
            rows.append({**row, "to_the_others_m": float(d.per_task[~to_phone].mean())})
    return pd.DataFrame(rows)


def phone_difference(desk: Desk, survey: str, folds: int = 5, seed: int = 20261201) -> pd.DataFrame:
    """What about another phone hurts KNN: its levels, or which APs it reports at all.

    In the training scans of TUJI1 every phone visited the same places. So a scan of phone B can be
    given the levels of phone A at the same place, or the set of reported APs of phone A. The map is
    that of phone A at the other places; k is 3.
    """
    scans = desk.library.open(survey)
    training = (scans.about["part"] == "train").to_numpy()
    about = scans.about[training].reset_index(names="row")
    first = about.drop_duplicates(["phone", "place"]).pivot(
        index="place", columns="phone", values="row"
    )
    first = first.dropna().astype(int).sort_index()  # the places every phone visited
    fold = np.random.default_rng(seed).permutation(len(first)) % folds
    rows = []
    for a, b in permutations(first.columns, 2):
        xy, own, theirs = scans.xy[first[a]], scans.dbm[first[a]], scans.dbm[first[b]]
        errors: dict[str, list] = {}
        for f in range(folds):
            in_map, asked = fold != f, fold == f
            aps = ~silent(own[in_map].T)
            mine, other = own[asked][:, aps], theirs[asked][:, aps]
            both = np.isfinite(mine) & np.isfinite(other)
            weakest = np.nanpercentile(theirs[in_map][:, aps], 5)
            kept_map = own[in_map][:, aps]
            queries = {
                "same_phone_m": (kept_map, mine),
                "its_reported_aps_m": (kept_map, np.where(both, mine, np.nan)),
                "its_levels_m": (kept_map, np.where(both, other, mine)),
                "other_phone_m": (kept_map, other),
                "weak_dropped_m": tuple(
                    np.where(x >= weakest, x, np.nan) for x in (kept_map, other)
                ),
            }
            for name, (chart, query) in queries.items():
                found = _mean_of_three(xy[in_map], with_level(chart), with_level(query))
                errors.setdefault(name, []).append(distance(found, xy[asked]))
        means = {name: float(np.concatenate(e).mean()) for name, e in errors.items()}
        rows.append({"mapped": a, "used": b, **means})
    return pd.DataFrame(rows)


def _mean_of_three(map_xy: np.ndarray, chart: np.ndarray, query: np.ndarray) -> np.ndarray:
    """KNN with k = 3 as I ran it for this table alone. A partition does not say which of several
    points at the same distance it takes, so another NumPy or processor can move the errors by a
    few millimetres. All other tables use `nearest.average_nearest`, which settles ties."""
    points, centre = nearest.points_and_means(map_xy, chart)
    squared = cdist(query, centre, "sqeuclidean")
    return points[np.argpartition(squared, 2, axis=1)[:, :3]].mean(axis=1)


# ---------------------------------------------------------------------- pieces of a single result
def against_reference(desk: Desk, shifts: list[str], pairs: list[list[str]]) -> pd.DataFrame:
    return pd.DataFrame(
        {"shift": shift, "method": m, "reference": ref, **desk.shift(shift).minus(m, ref).as_row()}
        for shift in shifts
        for m, ref in pairs
    )


def switched(desk: Desk, shifts: list[str], method: str, reference: str) -> pd.DataFrame:
    """A method that switches between two others, against staying with the first."""
    rows = []
    for shift in shifts:
        s = desk.shift(shift)
        d = s.minus(method, reference)
        did = np.array([bool(s.facts[t]["switched"]) for t in s.tasks])
        row = {"shift": shift, "method": method, "reference": reference, **d.as_row()}
        row |= {"tasks": len(did), "tasks_switched": int(did.sum())}
        row["difference_on_switched_m"] = float(d.per_task[did].mean()) if did.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def without_each_task(desk: Desk, shift: str, method: str, reference: str) -> pd.DataFrame:
    """The mean difference of a shift without each of its tasks in turn, the most helpful first."""
    s = desk.shift(shift)
    whole = s.minus(method, reference)
    rows = []
    for i, task in enumerate(s.tasks):
        rest = np.arange(len(s.tasks)) != i
        d = s.minus(method, reference, rest)
        scans = s.facts[task]["scans"]
        rows.append(
            {
                "left_out": task,
                "its_difference_m": whole.per_task[i],
                "test_scans": scans["test"],
                "pool_scans": scans["pool"],
                "all_tasks_m": whole.mean,
                "without_it_m": d.mean,
                "low_95": middle_95(d.draws)["low_95"],
                "high_95": middle_95(d.draws)["high_95"],
            }
        )
    return pd.DataFrame(rows).sort_values("its_difference_m", kind="stable")


def days_together(desk: Desk, shift, methods, reference, together: list[str]) -> pd.DataFrame:
    """Scans that one device took on one day may share more than their places. This draws them
    together instead of the places."""
    s = desk.shift(shift)
    answers = {
        task: replace(
            a,
            test_place=(
                a.about[together].astype(str).agg("|".join, axis=1) + f"@{a.group}"
            ).to_numpy(),
        )
        for task, a in s.answers.items()
    }
    rows = []
    for drawn, scored in (
        ("place", s),
        (" x ".join(together), ShiftErrors(s.errors, answers, s.rules)),
    ):
        for m in methods:
            rows.append({"drawn": drawn, "method": m, **scored.minus(m, reference).as_row()})
    return pd.DataFrame(rows).assign(reference=reference)


def planned_test_seeds(desk: Desk, family: str, shift: str, seeds: list[int]) -> pd.DataFrame:
    """The planned test on one shift, with its correction, under other seeds of the bootstrap. The
    first row has the seed of the plan. With the others one generator runs through the shifts in
    their order, where the main tables start it anew for each."""
    questions = desk.rules["planned_tests"][family]
    needed = list(dict.fromkeys(name for q in questions for name in q["shifts"]))
    rows = []
    for seed in [desk.rules["seed"], *seeds]:
        own = seed == desk.rules["seed"]
        rules = {**desk.rules, "seed": seed if own else np.random.default_rng(seed)}
        again = {k: ShiftErrors(desk.shift(k).errors, desk.shift(k).answers, rules) for k in needed}
        tests, _ = scoring.planned_tests(again, {family: questions}, rules["margin_m"])
        row = tests[tests["shift"] == shift].iloc[0]
        rows.append({"seed": seed, **row[["question", "p", "p_holm", "supported"]]})
    return pd.DataFrame(rows)


CHECKS = {
    f.__name__: f
    for f in (
        other_margins, neighbours_together, bootstrap_seeds, zscore_instead, one_phone_as_target, tuning, pool_cuts,
        distances_to_map, unheard_level, phone_difference, against_reference, switched, without_each_task,
        days_together, planned_test_seeds,
    )
}  # fmt: skip
PREPARED = {"tuning": run_tuning, "pool_cuts": run_pool_cuts}


def make_runs(desk: Desk, only: list[str] | None = None) -> None:
    """The positions that `tuning` and `pool_cuts` need. Both train networks."""
    checks = desk.scenario["checks"]
    asked = [name for name in PREPARED if name in checks and (only is None or name in only)]
    if not asked and only is not None:
        desk.say(f"nothing to run for {', '.join(only)}, `radiomap-drift score` is enough")
    runner.limit_threads(bool(asked))
    for name in asked:
        PREPARED[name](desk, **checks[name])


def side_tables(desk: Desk, only: list[str] | None = None) -> dict[str, pd.DataFrame]:
    found = {}
    for name, entry in desk.scenario.get("checks", {}).items():
        if only is not None and name not in only:
            continue
        settings = dict(entry)
        desk.say(f"{desk.name}: {name}")
        found[name] = CHECKS[settings.pop("use", name)](desk, **settings)
    return found
