"""The numbers in the README and in docs/ against the tables in outcomes/."""

import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
README = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
PROTOCOL = " ".join((ROOT / "docs" / "protocol.md").read_text(encoding="utf-8").split())
DATA = " ".join((ROOT / "docs" / "data.md").read_text(encoding="utf-8").split())


def outcome(name, index):
    return pd.read_csv(ROOT / "outcomes" / f"{name}.csv").set_index(index).sort_index()


def rows_after(heading, count):
    """The first `count` body rows of the table whose header line starts with `heading`."""
    lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(heading)) + 2
    return [[c.strip() for c in line.strip("|").split("|")] for line in lines[start:][:count]]


def brackets(low, high):
    return f"[{low:.2f}, {high:.2f}]"


SHIFTS = ["phones_tuji", "facing_library", "months_library", "months_office"]
COLUMNS = ["knn", "heq_knn", "coral_knn", "ot_knn", "mlp", "adabn_mlp", "tent_mlp", "dann_mlp"]


def test_table_of_errors_and_costs():
    errors = outcome("adaptation/mean_errors", ["shift", "method"])
    cost = outcome("adaptation/cost_of_shift", ["locator", "shift", "task"])
    for shift, row in zip(SHIFTS, rows_after("| Shift | Tasks | KNN, no shift", 4)):
        c = cost.loc["knn", shift, "all"]
        expected = [
            str(errors.loc[(shift, "knn"), "tasks"]),
            f"{errors.loc[(shift, 'knn_no_shift'), 'mean_error_m']:.2f}",
            f"{c['cost_m']:+.2f} {brackets(c['low_95'], c['high_95'])}",
            *(f"{errors.loc[(shift, m), 'mean_error_m']:.2f}" for m in COLUMNS),
        ]
        assert row[1:] == expected


def test_table_of_verdicts():
    table = outcome("adaptation/against_heq", ["shift", "method"])
    methods = ["coral_knn", "ot_knn", "adabn_mlp", "tent_mlp", "dann_mlp"]
    for shift, row in zip(SHIFTS, rows_after("| Shift | CORAL | OT", 4)):
        cells = [table.loc[(shift, m)] for m in methods]
        assert row[1:] == [f"{c['difference_m']:+.2f} {c['verdict']}" for c in cells]


def test_phrases_of_the_main_comparison():
    own = outcome("adaptation/against_own_locator", ["version", "shift", "method"])
    own = own["difference_m"]["all four shifts"]
    phone = outcome("stress/one_phone_as_target", "used")
    tuning = outcome("stress/tuning", ["shift", "method", "parameters"])
    worse = [own["phones_tuji", m] for m in ("heq_knn", "coral_knn", "ot_knn")]
    gains = [
        -own[s, m]
        for s in ("facing_library", "months_office")
        for m in ("coral_knn", "ot_knn", "adabn_mlp", "tent_mlp")
    ]
    without = tuning.loc[("months_office", "dann_mlp", "without domain loss"), "mean_error_m"]
    cuts = outcome("stress/pool_cuts", ["cut", "shift", "part", "pool", "method"])["difference_m"]
    late, early = (cuts["random", "months_office", part] for part in ("after 2019", "2019"))
    tasks = outcome("adaptation/errors_by_task", ["shift", "task"]).loc["months_office"].iloc[:6]
    in_2019 = [-(tasks[m] - tasks["mlp"]).mean() for m in ("adabn_mlp", "tent_mlp")]
    for phrase in (
        "by {:.2f}, {:.2f} and {:.2f} m".format(*worse),
        f"KNN is at {phone.loc['A12', 'knn']:.2f} m",
        f"in the other 16 pairs at {phone.loc['the others', 'knn']:.2f} m",
        f"HEQ makes the MLP {own['months_office', 'heq_mlp']:.2f} m worse",
        f"Without its adversarial part the error is {without:.2f} m",
        f"Four of them gain {min(gains):.1f} to {max(gains):.1f} m",
        "by {:.2f} and {:.2f} m in the three surveys".format(
            *(-late["whole", m] for m in ("coral_knn", "ot_knn"))
        ),
        "by {:.2f} and {:.2f} m in the six of 2019".format(
            *(-early["whole", m] for m in ("coral_knn", "ot_knn"))
        ),
        "AdaBN and TENT gain {:.2f} and {:.2f} m in 2019 too".format(*in_2019),
    ):
        assert phrase in README
    tuned = tuning[tuning["best_on_test_labels"]].loc[["phones_tuji", "months_library"]]
    assert (tuned["difference_m"] > -0.5).all() and len(tuned) == 6
    assert not own.loc[["phones_tuji"]].lt(-0.5).any()


def test_no_method_gains_the_margin_everywhere():
    margins = outcome("stress/other_margins", ["margin_m", "method"])["everywhere"].groupby(
        level=[0, 1]
    )
    passed = margins.all()
    assert set(passed[passed].index) == {
        (d, m) for d in (0.1, 0.2) for m in ("adabn_mlp", "tent_mlp")
    }


def test_verdicts_that_need_independent_neighbours():
    planned = outcome("adaptation/against_heq", ["shift", "method"])["verdict"]
    squares = outcome("stress/neighbours_together", ["comparison", "square_m", "shift", "method"])
    squares = squares.loc["against_heq", "verdict"]
    changed = {}
    for size in (3, 5):
        now = squares[size].reindex(planned.index)
        changed[size] = set(planned.index[now != planned])
        assert (now[now != planned] == "inconclusive").all()
    assert changed[3] == {
        ("phones_tuji", "tent_mlp"),
        ("months_library", "adabn_mlp"),
        ("months_library", "tent_mlp"),
        ("facing_library", "adabn_mlp"),
    }
    assert changed[5] == changed[3] | {("months_library", "dann_mlp")}
    seeds = outcome("stress/bootstrap_seeds", ["square_m", "shift", "method"])
    moving = {
        k[1:] for k, r in seeds.loc[[3]].iterrows() if r["inconclusive"] not in (0, r["seeds"])
    }
    assert moving == {("months_library", "adabn_mlp"), ("facing_library", "adabn_mlp")}


def test_unwelcome_results_in_the_protocol():
    levels = outcome("stress/unheard_level", ["comparison", "unheard_dbm"])["difference_m"]
    z = outcome("stress/zscore_instead", ["shift", "method", "reference"])["difference_m"]
    seeds = outcome("adaptation/one_seed_at_a_time", "seed")["same_as_mean_of_seeds"]
    cuts = outcome("stress/pool_cuts", ["cut", "shift", "part", "pool", "method"])["difference_m"]
    side = cuts["side to side", "months_office", "all", "own half"]
    half = cuts["random", "months_office", "2019", "other half"]
    own = outcome("adaptation/against_own_locator", ["version", "method"])["everywhere"]
    assert len(own) == 3 * 7 * 4 - 7 and not own.any()  # the answer to question 2, three times
    assert seeds[0] == 17 and set(seeds[1:]) == {19, 20}
    for phrase in (
        f"makes plain KNN {-levels['knn against knn at the first level', -100.0]:.2f} m better",
        f"The z-score is {-z['phones_tuji', 'zscore_knn', 'heq_knn']:.2f} m better than HEQ",
        f"CORAL and OT end {side['coral_knn']:.2f} and {side['ot_knn']:.2f} m worse than KNN",
        f"AdaBN {side['adabn_mlp']:.2f} m worse than the MLP",
        f"it is {-half['coral_knn']:.2f} and {-half['ot_knn']:.2f} m in the six of 2019",
        "17 of the 20 verdicts of question 1 stay the same",
    ):
        assert phrase in PROTOCOL


def test_distances_in_the_texts():
    far = outcome("stress/distances_to_map", "shift")
    tuji, facing, months = (far.loc[s] for s in SHIFTS[:3])
    office = far.loc["months_office"]
    for phrase in (
        f"map points are {tuji['map_spacing_m']:.2f} m apart (median)",
        f"the points of the map are {facing['map_spacing_m']:.2f} m apart",
        f"49 points, {office['map_spacing_m']:.2f} m apart",
    ):
        assert phrase in DATA
    for shift in (facing, months):
        at_a_point, scans = int(shift["scans_at_a_map_point"]), int(shift["test_scans"])
        assert f"{at_a_point:,} of {scans:,}" in PROTOCOL


def test_every_table_named_in_the_protocol_exists():
    names = set(re.findall(r"`([a-z_]+)\.csv`", PROTOCOL))
    main = {p.stem for p in (ROOT / "outcomes" / "adaptation").glob("*.csv")}
    assert names <= main
    section = PROTOCOL.split("## Added later")[1].split("## Other analyses")[0]
    side = {p.stem for p in (ROOT / "outcomes" / "stress").glob("*.csv")}
    named = set(re.findall(r"`([a-z_]+)`", section))
    assert side <= named


PAGES = sorted([ROOT / "README.md", ROOT / "outcomes" / "README.md", *(ROOT / "docs").glob("*.md")])


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_links_inside_the_repository_lead_somewhere(page):
    text = page.read_text(encoding="utf-8")
    for target in re.findall(r"\]\((?!https?:)([^)#]+)\)", text):
        assert (page.parent / target).exists(), target
