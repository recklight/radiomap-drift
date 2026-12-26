"""Runs the methods of a scenario on its tasks and stores the estimated positions.

A method is a function of a `Workbench` and of `on`, which names the scans to locate ("test" or
"no_shift"). It returns one position per scan, the networks one set of them per seed. A scenario
file lists methods by name; an entry can also carry settings for the function (`{"use": "ot_knn",
"strength": 0.01}`). A scenario that needs methods from another module names it under `methods_from`.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from functools import partial
from importlib import import_module
from pathlib import Path

import numpy as np

from .alignment import coral, transport
from .alignment.per_scan import SCALINGS
from .matching import nearest, reported_only
from .radiomap import Task, silent, with_level
from .scenarios import unroll
from .surveys import Library

THREADS = 4
SEEDS = (0, 1, 2, 3, 4)


class Workbench:
    """One task, with what several methods need worked out only once."""

    def __init__(self, task: Task, networks: Networks | None = None):
        self.task = task
        self.map_xy = task.map_xy
        self.networks = networks if networks is not None else Networks()
        self.facts: dict = {}
        self._scaled: dict = {}
        self._k: dict[str, int] = {}

    def heard(self, which: str) -> np.ndarray:
        """The scans of one role ("map", "pool", "test", "no_shift") as recorded, NaN = not heard."""
        return getattr(self.task, f"{which}_dbm")

    def values(self, which: str, scaling: str = "raw") -> np.ndarray:
        """The same with -110 dBm for an unheard AP and, on request, scaled scan by scan."""
        if (which, scaling) not in self._scaled:
            self._scaled[which, scaling] = SCALINGS[scaling](with_level(self.heard(which)))
        return self._scaled[which, scaling]

    def k(self, scaling: str = "raw") -> int:
        if scaling not in self._k:
            k, error = nearest.best_k(self.map_xy, self.values("map", scaling))
            self._k[scaling] = self.facts[f"k_{scaling}"] = k
            if scaling == "raw":
                self.facts["held_out_error_m"] = error
        return self._k[scaling]

    def by_nearest(self, map_values: np.ndarray, scans: np.ndarray, scaling: str = "raw"):
        return nearest.locate(self.map_xy, map_values, scans, self.k(scaling))

    def mlps(self, scaling: str = "raw") -> list:
        locators, training = self.networks.on(self, scaling)
        self.facts.setdefault("training", {})[scaling] = training
        return locators


class Networks:
    """The MLPs of the current map, one per seed and scaling. Tasks that share a map share them.
    `known` can hold the weight decay and epochs from an earlier run, by map and scaling; without
    it they are chosen again, which takes most of the time."""

    def __init__(self, seeds: tuple[int, ...] = SEEDS):
        self.seeds = seeds
        self.known: dict = {}
        self._source: str | None = None
        self._kept: dict = {}

    def on(self, bench: Workbench, scaling: str) -> tuple[list, dict]:
        from .networks import backbone

        if bench.task.source != self._source:
            self._source, self._kept = bench.task.source, {}
        if scaling not in self._kept:
            inputs = bench.map_xy, bench.values("map", scaling)
            chosen = self.known.get((self._source, scaling)) or backbone.choose_training(*inputs)
            trained = [backbone.train(*inputs, seed=s, **chosen) for s in self.seeds]
            self._kept[scaling] = trained, chosen
        return self._kept[scaling]


# ------------------------------------------------------------------------------- methods
def knn(bench: Workbench, on: str, scaling: str = "raw") -> np.ndarray:
    return bench.by_nearest(bench.values("map", scaling), bench.values(on, scaling), scaling)


def coral_knn(bench: Workbench, on: str) -> np.ndarray:
    parts = (bench.values(which) for which in ("map", "pool", on))
    return bench.by_nearest(*coral.recolour(*parts))


def ot_knn(bench: Workbench, on: str, strength: float = 0.1) -> np.ndarray:
    parts = (bench.values(which) for which in ("map", "pool", on))
    moved, converged = transport.carry_to_map(*parts, strength=strength)
    if not converged:
        bench.facts.setdefault("ot_not_converged", []).append(strength)
    return bench.by_nearest(bench.values("map"), moved)


def without_missing(bench: Workbench, on: str, rule: Callable) -> np.ndarray:
    return rule(bench.map_xy, bench.heard("map"), bench.heard(on), bench.k())


def knn_weighted(bench: Workbench, on: str) -> np.ndarray:
    points, centre = nearest.points_and_means(bench.map_xy, bench.heard("map"))
    charge = nearest.charge_for_silence(centre)
    squared = nearest.split_distance(bench.heard(on), centre, charge)
    return nearest.average_nearest(squared, points, bench.k(), weighted=True)


def mlp(bench: Workbench, on: str, scaling: str = "raw") -> np.ndarray:
    return np.stack([net.locate(bench.values(on, scaling)) for net in bench.mlps(scaling)])


def adabn_mlp(bench: Workbench, on: str) -> np.ndarray:
    from .networks import batchnorm

    pool, scans = bench.values("pool"), bench.values(on)
    return np.stack([batchnorm.adabn(net, pool, scans) for net in bench.mlps()])


def tent_mlp(bench: Workbench, on: str, **settings) -> np.ndarray:
    from .networks import batchnorm

    found = [batchnorm.sharpen(net, bench.values(on), **settings) for net in bench.mlps()]
    bench.facts["tent_joined_last_batch"] = any(joined for _, joined in found)
    return np.stack([positions for positions, _ in found])


def dann_mlp(bench: Workbench, on: str, **settings) -> np.ndarray:
    from .networks import adversarial

    training, seeds = bench.networks.on(bench, "raw")[1], bench.networks.seeds
    inputs = bench.map_xy, bench.values("map"), bench.values("pool")
    trained = [
        adversarial.train_against_domain(*inputs, seed=s, **training, **settings) for s in seeds
    ]
    return np.stack([net.locate(bench.values(on)) for net in trained])


METHODS: dict[str, Callable] = {
    "knn": knn,
    "heq_knn": partial(knn, scaling="heq"),
    "zscore_knn": partial(knn, scaling="zscore"),
    "coral_knn": coral_knn,
    "ot_knn": ot_knn,
    "knn_weighted": knn_weighted,
    "reported_only": partial(without_missing, rule=reported_only.leave_out_missing),
    "strongest_ap": partial(
        without_missing, rule=partial(reported_only.by_differences, to_strongest=True)
    ),
    "all_pairs": partial(
        without_missing, rule=partial(reported_only.by_differences, to_strongest=False)
    ),
    "rank_order": partial(without_missing, rule=reported_only.by_rank_correlation),
    "mlp": mlp,
    "heq_mlp": partial(mlp, scaling="heq"),
    "zscore_mlp": partial(mlp, scaling="zscore"),
    "adabn_mlp": adabn_mlp,
    "tent_mlp": tent_mlp,
    "dann_mlp": dann_mlp,
}


def methods_of(scenario: dict) -> dict[str, Callable]:
    known = dict(METHODS)
    if "methods_from" in scenario:
        known |= import_module(f"{__package__}.{scenario['methods_from']}").METHODS
    unknown = {entry.get("use", name) for name, entry in scenario["methods"].items()} - set(known)
    if unknown:
        raise ValueError(f"no method {', '.join(sorted(unknown))}; there are {', '.join(known)}")
    chosen = {}
    for name, entry in scenario["methods"].items():
        settings = dict(entry)
        function = known[settings.pop("use", name)]
        chosen[name] = partial(function, on=settings.pop("on", "test"), **settings)
    return chosen


# ------------------------------------------------------------------------------- running
def place_all(bench: Workbench, methods: dict[str, Callable]) -> dict[str, np.ndarray]:
    """Positions per method. A scan without any AP of the map goes to the centre of the map."""
    centre = bench.map_xy.mean(axis=0)
    found = {}
    for name, method in methods.items():
        positions = method(bench)
        unplaced = silent(bench.heard(method.keywords.get("on", "test")))
        positions[..., unplaced, :] = centre
        if not np.isfinite(positions).all():
            raise FloatingPointError(
                f"{bench.task.name}: {name} gave positions that are not finite"
            )
        found[name] = positions
    return found


def file_stem(task_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9.-]+", "_", task_name)


def store(folder: Path, task: Task, found: dict[str, np.ndarray], facts: dict) -> None:
    """The positions go last and under a temporary name first, so that a file that is there is
    complete and has its facts next to it."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{file_stem(task.name)}.npz"
    path.with_suffix(".json").write_text(
        json.dumps({"task": task.name, "source": task.source, **facts}, indent=1), encoding="utf-8"
    )
    unfinished = path.with_suffix(".part.npz")
    np.savez(unfinished, **found)
    os.replace(unfinished, path)


def read_back(folder: Path, task_name: str) -> tuple[dict[str, np.ndarray], dict]:
    path = folder / f"{file_stem(task_name)}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; `radiomap-drift run` writes it")
    with np.load(path) as arrays:
        found = {name: arrays[name] for name in arrays.files}
    return found, json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))


def limit_threads(needs_networks: bool) -> None:
    """Sums in training depend on the number of threads. I ran the main comparison with 4."""
    if needs_networks:
        import torch

        torch.set_num_threads(THREADS)


def run(
    name: str,
    library: Library,
    runs: Path,
    shifts: list[str] | None = None,
    say: Callable[[str], None] = print,
) -> None:
    """Every task of the scenario that is not in `runs` yet."""
    scenario = unroll.scenario(name)
    methods = methods_of(scenario)
    limit_threads(any(m.endswith(("mlp", "mlp_no_shift")) for m in methods))
    for shift in shifts or scenario["shifts"]:
        config = scenario["shifts"][shift]
        folder = runs / name / shift
        networks = Networks()
        here = {m: f for m, f in methods.items() if m not in config.get("skip_methods", [])}
        for task in unroll.tasks(shift, config, library.open(config["survey"], config.get("only"))):
            if (folder / f"{file_stem(task.name)}.npz").exists():
                continue
            begun = time.perf_counter()
            bench = Workbench(task, networks)
            found = place_all(bench, here)
            seconds = round(time.perf_counter() - begun, 1)
            store(folder, task, found, {**task.facts, **bench.facts, "seconds": seconds})
            say(f"{shift}: {task.name}, {seconds} s")
