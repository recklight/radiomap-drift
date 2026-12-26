"""Scores the stored positions of a scenario and writes its tables.

The error of a scan is its distance to where it was taken, averaged over the seeds for a network. A
shift is summed up by the mean over its tasks. Intervals and tests come from one bootstrap that
draws the places of the test scans, not the scans, since scans of one place are alike; each draw is
used for all tasks and methods of a shift, so differences between methods are paired.

A difference is tested against a margin and gets one of four verdicts: better or worse by more
than the margin, equivalent (inside the margin), or inconclusive.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .runner import read_back
from .scenarios import unroll
from .scenarios.unroll import Answer
from .surveys import Library

LEVEL = 0.05
ROWS_NAMED = 10  # of a table that differs from the stored one
OUTSIDE_MAP_M = 1e-5  # the probabilities of the networks are 32-bit, which costs a few micrometres


# ----------------------------------------------------------------------------- statistics
class PlaceDraws:
    """How often each place is drawn, one row per bootstrap draw. Places are drawn within their
    group, a floor for instance, as many as the group has."""

    def __init__(self, places: dict[str, set[str]], seed: int, draws: int):
        rng = np.random.default_rng(seed)
        self.column: dict[str, int] = {}
        counts = []
        for group in sorted(places):
            names = sorted(places[group])
            self.column |= {name: len(self.column) + i for i, name in enumerate(names)}
            drawn = rng.integers(0, len(names), size=(draws, len(names)))
            flat = (drawn + np.arange(draws)[:, None] * len(names)).ravel()
            count = np.bincount(flat, minlength=draws * len(names))
            counts.append(count.reshape(draws, -1).astype(float))
        self.times = np.hstack(counts)

    def drawn_means(self, errors: np.ndarray, places: np.ndarray) -> np.ndarray:
        """The mean error in every draw; NaN in a draw that has none of the places."""
        where = np.array([self.column[p] for p in places])
        width = len(self.column)
        total = self.times @ np.bincount(where, weights=errors, minlength=width)
        scans = self.times @ np.bincount(where, minlength=width).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return total / scans


def middle_95(draws: np.ndarray) -> dict[str, float]:
    low, high = np.percentile(draws[np.isfinite(draws)], [2.5, 97.5])
    return {"low_95": float(low), "high_95": float(high)}


def chances(draws: np.ndarray, margin: float) -> dict[str, float]:
    """One-sided bootstrap p-values against the margin. A small `p_better` speaks for a gain of
    more than the margin; a small `p_no_loss` only rules out a loss of that size."""
    draws = draws[np.isfinite(draws)]
    above, below = np.sum(draws >= margin), np.sum(draws <= -margin)
    n = len(draws) + 1
    return {
        "p_better": (1 + np.sum(draws >= -margin)) / n,
        "p_worse": (1 + np.sum(draws <= margin)) / n,
        "p_equivalent": (1 + max(above, below)) / n,
        "p_no_loss": (1 + above) / n,
    }


def holm(p: list[float]) -> np.ndarray:
    """Holm's step-down correction."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    stepped = np.minimum(1.0, p[order] * np.arange(len(p), 0, -1))
    corrected = np.empty(len(p))
    corrected[order] = np.maximum.accumulate(stepped)
    return corrected


def add_verdicts(table: pd.DataFrame) -> pd.DataFrame:
    """Better and worse are corrected as one family, equivalent as another."""
    n = len(table)
    both = holm([*table["p_better"], *table["p_worse"]])
    table["p_better_holm"], table["p_worse_holm"] = both[:n], both[n:]
    table["p_equivalent_holm"] = holm(list(table["p_equivalent"]))
    verdict = np.full(n, "inconclusive", dtype=object)
    for word in ("equivalent", "worse", "better"):
        verdict[(table[f"p_{word}_holm"] < LEVEL).to_numpy()] = word
    return table.assign(verdict=verdict)


# ----------------------------------------------------------------------- errors of a shift
@dataclass
class Difference:
    """One method minus another over a shift."""

    mean: float
    draws: np.ndarray
    per_task: np.ndarray

    def as_row(self) -> dict[str, float]:
        return {"difference_m": self.mean, **middle_95(self.draws)}


def distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sqrt(((a - b) ** 2).sum(axis=-1))


class ShiftErrors:
    """The errors of all methods in all tasks of one shift, and their bootstrap."""

    def __init__(self, errors: dict, answers: dict[str, Answer], rules: dict, facts=None):
        self.errors = errors  # task -> method -> (scans,), or (seeds, scans) for a network
        self.answers = {task: answers[task] for task in errors}
        self.rules = rules
        self.facts = facts or {}
        places: dict[str, set[str]] = {}
        for a in self.answers.values():
            of_group = places.setdefault(a.group, set())
            of_group.update(a.test_place)
            of_group.update(() if a.no_shift_place is None else a.no_shift_place)
        self.draws = PlaceDraws(places, rules["seed"], rules["draws"])
        self._means: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    @property
    def tasks(self) -> list[str]:
        return list(self.errors)

    @property
    def methods(self) -> list[str]:
        return list(next(iter(self.errors.values())))

    def of_scans(self, task: str, method: str) -> np.ndarray:
        errors = self.errors[task][method]
        return errors.mean(axis=0) if errors.ndim == 2 else errors

    def per_task(self, method: str) -> tuple[np.ndarray, np.ndarray]:
        """Mean error of each task, and the same in each draw (tasks x draws)."""
        if method not in self._means:
            means, draws = [], []
            for task, a in self.answers.items():
                errors = self.of_scans(task, method)
                places = a.no_shift_place if method.endswith("no_shift") else a.test_place
                means.append(errors.mean())
                draws.append(self.draws.drawn_means(errors, places))
            self._means[method] = np.array(means), np.vstack(draws)
        return self._means[method]

    def mean(self, method: str) -> float:
        return float(self.per_task(method)[0].mean())

    def mean_draws(self, method: str, tasks=slice(None)) -> np.ndarray:
        """Tasks that lost all their places in a draw are left out of it."""
        return np.nanmean(self.per_task(method)[1][tasks], axis=0)

    def minus(self, method: str, reference: str, tasks=slice(None)) -> Difference:
        a, b = self.per_task(method)[0][tasks], self.per_task(reference)[0][tasks]
        draws = self.mean_draws(method, tasks) - self.mean_draws(reference, tasks)
        return Difference(float(a.mean() - b.mean()), draws, a - b)

    def only(self, tasks: list[str] | None = None, seed: int | None = None) -> ShiftErrors:
        """The same shift with some of its tasks, or with one seed of the networks."""

        def chosen(errors):
            return errors[seed] if seed is not None and errors.ndim == 2 else errors

        kept = {
            task: {m: chosen(e) for m, e in of_task.items()}
            for task, of_task in self.errors.items()
            if tasks is None or task in tasks
        }
        return ShiftErrors(kept, self.answers, self.rules, self.facts)


def gather(name: str, shift: str, runs: Path, library: Library, scenario: dict | None = None):
    """The true positions are read here, after everything has been located."""
    scenario = scenario or unroll.scenario(name)
    config = scenario["shifts"][shift]
    scans = library.open(config["survey"], config.get("only"))
    answers = unroll.answers(config, scans)
    errors, facts = {}, {}
    for task, a in answers.items():
        found, facts[task] = read_back(runs / name / shift, task)
        check_inside_map(task, found, a.map_xy)
        errors[task] = {
            m: distance(xy, a.no_shift_xy if m.endswith("no_shift") else a.test_xy)
            for m, xy in found.items()
        }
    scored = ShiftErrors(errors, answers, scenario["scoring"], facts)
    check_map_works(shift, scored)
    return scored


def check_inside_map(task: str, found: dict[str, np.ndarray], map_xy: np.ndarray) -> None:
    low, high = map_xy.min(axis=0) - OUTSIDE_MAP_M, map_xy.max(axis=0) + OUTSIDE_MAP_M
    for method, xy in found.items():
        if not ((xy >= low) & (xy <= high)).all():  # false for NaN as well
            raise ValueError(f"{task}: {method} has positions outside the map")


def check_map_works(shift: str, scored: ShiftErrors) -> None:
    """Fixed before the first run: a shift is only scored if KNN without a shift is at least 30 %
    better than always answering with the centre of the map. All of them passed."""
    if "knn_no_shift" not in scored.methods:
        return
    centre = [
        distance(a.no_shift_xy, a.map_xy.mean(axis=0)).mean() for a in scored.answers.values()
    ]
    if scored.mean("knn_no_shift") > 0.7 * np.mean(centre):
        raise ValueError(f"{shift}: KNN is hardly better than the centre of the map")


# --------------------------------------------------------------------------------- tables
Shifts = dict[str, ShiftErrors]


def mean_errors(shifts: Shifts) -> pd.DataFrame:
    rows = []
    for shift, s in shifts.items():
        for m in s.methods:
            row = {"shift": shift, "method": m, "tasks": len(s.tasks), "mean_error_m": s.mean(m)}
            rows.append({**row, **middle_95(s.mean_draws(m))})
    return pd.DataFrame(rows)


def typical_errors(shifts: Shifts) -> pd.DataFrame:
    """Other summaries than the mean: the median task, the median and 90th percentile of the scans
    (their means over the tasks), and how much the mean moves with the seed of the networks."""
    rows = []
    for shift, s in shifts.items():
        for m in s.methods:
            of_scans = [np.percentile(s.of_scans(t, m), [50, 90]) for t in s.tasks]
            median, p90 = np.mean(of_scans, axis=0)
            errors = [s.errors[t][m] for t in s.tasks]
            by_seed = np.nan
            if errors[0].ndim == 2:
                by_seed = np.mean([e.mean(axis=1) for e in errors], axis=0).std(ddof=1)
            rows.append(
                {
                    "shift": shift,
                    "method": m,
                    "median_over_tasks_m": float(np.median(s.per_task(m)[0])),
                    "median_error_m": median,
                    "p90_error_m": p90,
                    "sd_over_seeds_m": by_seed,
                }
            )
    return pd.DataFrame(rows)


def errors_by_task(shifts: Shifts, facts: Callable[[dict], dict]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "shift": shift,
            "task": task,
            **{m: float(s.per_task(m)[0][i]) for m in s.methods},
            **facts(s.facts.get(task, {})),
        }
        for shift, s in shifts.items()
        for i, task in enumerate(s.tasks)
    )


def compared(shifts: Shifts, pairs: list[tuple[str, str]], margin: float) -> pd.DataFrame:
    """Every pair (method, reference) in every shift, with a verdict corrected over this table."""
    rows = []
    for shift, s in shifts.items():
        for method, reference in pairs:
            d = s.minus(method, reference)
            p = chances(d.draws, margin)
            del p["p_no_loss"]
            row = {"shift": shift, "method": method, "reference": reference}
            rows.append({**row, "tasks": len(d.per_task), **d.as_row(), **p})
    return add_verdicts(pd.DataFrame(rows))


def by_task(shifts: Shifts, pairs: list[tuple[str, str]], margin: float) -> pd.DataFrame:
    """The same pairs seen from the single tasks: does a mean rest on a few of them?"""
    rows = []
    for shift, s in shifts.items():
        for method, reference in pairs:
            d = s.minus(method, reference)
            rows.append(
                {
                    "shift": shift,
                    "method": method,
                    "reference": reference,
                    "percent": 100 * d.mean / s.mean(reference),
                    "median_over_tasks_m": float(np.median(d.per_task)),
                    "tasks_better": int(np.sum(d.per_task <= -margin)),
                    "tasks_worse": int(np.sum(d.per_task >= margin)),
                }
            )
    return pd.DataFrame(rows)


def gains_everywhere(shifts: Shifts, own: dict[str, str], margin: float) -> pd.DataFrame:
    """Does a method beat its own unadapted locator by the margin in every shift? The largest
    p-value over the shifts has to pass, corrected over the methods."""
    rows = []
    for method, locator in own.items():
        parts = {shift: s.minus(method, locator) for shift, s in shifts.items()}
        p = {shift: chances(d.draws, margin)["p_better"] for shift, d in parts.items()}
        for shift, d in parts.items():
            row = {"method": method, "own_locator": locator, "shift": shift, **d.as_row()}
            row["median_over_tasks_m"] = float(np.median(d.per_task))
            rows.append({**row, "p_better": p[shift], "largest_p": max(p.values())})
    table = pd.DataFrame(rows)
    largest = table.drop_duplicates("method").set_index("method")["largest_p"]
    corrected = pd.Series(holm(list(largest)), index=largest.index)
    table["largest_p_holm"] = table["method"].map(corrected)
    return table.assign(everywhere=table["largest_p_holm"] < LEVEL)


def reduced(shifts: Shifts, without_shift: str = "", without_task: str = "") -> Shifts:
    kept = {}
    for name, s in shifts.items():
        if name != without_shift:
            tasks = [t for t in s.tasks if t != without_task]
            kept[name] = s if len(tasks) == len(s.tasks) else s.only(tasks=tasks)
    return kept


def cost_of_shift(shifts: Shifts, locators=("knn", "mlp")) -> pd.DataFrame:
    rows = []
    for shift, s in shifts.items():
        for locator in locators:
            before = f"{locator}_no_shift"
            (own, own_draws), (now, now_draws) = s.per_task(before), s.per_task(locator)
            d = s.minus(locator, before)
            cost = {"cost_m": d.mean, **middle_95(d.draws)}
            head = {"shift": shift, "locator": locator}
            whole = {"no_shift_m": s.mean(before), "shifted_m": s.mean(locator)}
            rows.append({**head, "task": "all", **whole, **cost})
            for i, task in enumerate(s.tasks):
                one = {"no_shift_m": own[i], "shifted_m": now[i], "cost_m": now[i] - own[i]}
                rows.append({**head, "task": task, **one, **middle_95(now_draws[i] - own_draws[i])})
    return pd.DataFrame(rows)


def one_seed_at_a_time(shifts: Shifts, rules: dict, heq: pd.DataFrame, own: pd.DataFrame):
    """The verdicts again with a single seed of the networks instead of the mean over five."""
    rows = []
    for seed in range(5):
        single = {shift: s.only(seed=seed) for shift, s in shifts.items()}
        now = compared(single, list(rules["against_heq"].items()), rules["margin_m"])
        everywhere = gains_everywhere(single, rules["against_own_locator"], rules["margin_m"])
        rows.append(
            {
                "seed": seed,
                "verdicts_against_heq": len(now),
                "same_as_mean_of_seeds": int((now["verdict"] == heq["verdict"]).sum()),
                "methods": everywhere["method"].nunique(),
                "same_answer": int(
                    (everywhere["everywhere"] == own["everywhere"])
                    .groupby(everywhere["method"])
                    .all()
                    .sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def tasks_gained_or_lost(shifts: Shifts, rules: dict) -> pd.DataFrame:
    """Median and number of tasks past the margin, for both comparisons of the plan. For the gains
    over the own locator there is also a p-value for each shift alone, corrected over all pairs of
    method and shift. The plan has no such test; it decides nothing."""
    heq, own = (list(rules[f"against_{r}"].items()) for r in ("heq", "own_locator"))
    margin = rules["margin_m"]
    single = by_task(shifts, own, margin)
    single["p_better"] = compared(shifts, own, margin)["p_better"]
    single["p_better_holm_all"] = holm(list(single["p_better"]))
    return pd.concat([by_task(shifts, heq, margin), single], ignore_index=True)


def planned_tests(shifts: Shifts, plan: dict, margin: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Questions fixed in advance, in families that are corrected apart. A question with several
    parts is answered yes only if every part is, so its p-value is the largest of them. Returns
    the questions and the parts."""
    tests, parts = [], []
    for family, questions in plan.items():
        answered = []
        for q in questions:
            asks = {"a gain": "p_better", "no loss": "p_no_loss"}[q["asks"]]
            of_q = []
            for shift in q["shifts"]:
                for reference in q["against"]:
                    d = shifts[shift].minus(q["method"], reference)
                    row = {"shift": shift, "method": q["method"], "reference": reference}
                    of_q.append({**row, **d.as_row(), "p": chances(d.draws, margin)[asks]})
            worst = max(of_q, key=lambda r: r["p"])
            head = {"family": family, "question": q["question"], "asks": q["asks"]}
            answered.append({**head, "parts": len(of_q), **worst})
            parts += [{"question": q["question"], **r} for r in of_q if len(of_q) > 1]
        corrected = holm([a["p"] for a in answered])
        tests += [{**a, "p_holm": p, "supported": p < LEVEL} for a, p in zip(answered, corrected)]
    return pd.DataFrame(tests), pd.DataFrame(parts)


# --------------------------------------------------------------------------- whole scenario
def training_facts(facts: dict) -> dict:
    row = {f"k_{s}": facts.get(f"k_{s}") for s in ("raw", "heq", "zscore")}
    for scaling in ("raw", "heq"):
        chosen = facts.get("training", {}).get(scaling, {})
        row |= {f"{key}_{scaling}": chosen.get(key) for key in ("weight_decay", "epochs")}
    return row | {"tent_joined_last_batch": facts.get("tent_joined_last_batch")}


def adaptation_tables(shifts: Shifts, rules: dict) -> dict[str, pd.DataFrame]:
    margin, own = rules["margin_m"], rules["against_own_locator"]
    heq = compared(shifts, list(rules["against_heq"].items()), margin)
    answers = {
        name: gains_everywhere(reduced(shifts, **left_out), own, margin)
        for name, left_out in rules["versions"].items()
    }
    first = next(iter(answers.values()))
    return {
        "mean_errors": mean_errors(shifts),
        "typical_errors": typical_errors(shifts),
        "errors_by_task": errors_by_task(shifts, training_facts),
        "against_heq": heq,
        "against_own_locator": pd.concat(
            [t.assign(version=name) for name, t in answers.items()], ignore_index=True
        ),
        "cost_of_shift": cost_of_shift(shifts),
        "one_seed_at_a_time": one_seed_at_a_time(shifts, rules, heq, first),
        "tasks_gained_or_lost": tasks_gained_or_lost(shifts, rules),
    }


def matching_tables(shifts: Shifts, rules: dict) -> dict[str, pd.DataFrame]:
    margin = rules["margin_m"]
    tests, parts = planned_tests(shifts, rules["planned_tests"], margin)
    others = []
    for plan, asked in rules["against_others"].items():
        pairs = [(asked["method"], reference) for reference in asked["against"]]
        table = compared({k: shifts[k] for k in asked["shifts"]}, pairs, margin)
        table.insert(0, "plan", plan)
        others.append(table)
    return {
        "mean_errors": mean_errors(shifts),
        "errors_by_task": errors_by_task(shifts, matching_facts),
        "planned_tests": tests,
        "planned_test_parts": parts,
        "against_others": pd.concat(others, ignore_index=True),
    }


def matching_facts(facts: dict) -> dict:
    return {name: facts[name] for name in ("k_raw", "ratio", "spread_db")}


def main_tables(shifts: Shifts, rules: dict) -> dict[str, pd.DataFrame]:
    return (matching_tables if "planned_tests" in rules else adaptation_tables)(shifts, rules)


def unlike(before: Path, now: Path, name: str) -> str:
    """How a table differs from the one of the same name in another folder, row by row. Numbers
    count as the same within 1e-9 of their size."""
    if not (before / f"{name}.csv").exists():
        return "nothing to compare with"
    a, b = (pd.read_csv(folder / f"{name}.csv") for folder in (before, now))
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return "has other rows or columns"
    is_float = pd.api.types.is_float_dtype
    numbers = [c for c in a.columns if is_float(a[c]) and is_float(b[c])]
    words = [c for c in a.columns if not pd.api.types.is_numeric_dtype(a[c])]
    gap = (a[numbers] - b[numbers]).abs()
    same = (a == b) | (a.isna() & b.isna())
    same[numbers] |= gap <= 1e-9 * a[numbers].abs().clip(lower=1e-3)
    rows = [i for i in a.index if not same.loc[i].all()]
    if not rows:
        return "the same"
    lines = [f"{len(rows)} of {len(a)} rows differ, numbers by up to {gap.max().max():.2g}"]
    for i in rows[:ROWS_NAMED]:
        row = ", ".join(str(a.loc[i, c]) for c in words)
        lines.append(f"    line {i + 2}, {row}: {', '.join(a.columns[~same.loc[i]])}")
    if len(rows) > ROWS_NAMED:
        lines.append(f"    and {len(rows) - ROWS_NAMED} more")
    return "\n".join(lines)


def write(tables: dict[str, pd.DataFrame], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False, lineterminator="\n")
