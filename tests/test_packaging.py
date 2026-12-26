import ast
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import radiomap_drift
from radiomap_drift.scenarios import unroll
from radiomap_drift.surveys import archives

ROOT = Path(__file__).parents[1]
VCM = [
    "radiomap_drift/matching/missing_aps.py",
    "radiomap_drift/scenarios/missing_aps.json",
    "docs/visibility-matching.md",
    "tests/test_missing_aps.py",
]


def test_one_version_everywhere():
    of_project = re.search(
        r'^version = "(.+)"', (ROOT / "pyproject.toml").read_text(), re.MULTILINE
    )
    of_citation = re.search(r"^version: (.+)$", (ROOT / "CITATION.cff").read_text(), re.MULTILINE)
    assert of_project[1] == of_citation[1] == radiomap_drift.__version__


def test_the_oldest_python_can_parse_the_code():
    for path in ROOT.rglob("*.py"):
        if ".venv" not in path.parts:
            ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 10))


def test_every_folder_of_the_package_is_shipped():
    listed = re.search(r"packages = \[(.*?)\]", (ROOT / "pyproject.toml").read_text(), re.DOTALL)[1]
    folders = {
        ".".join(p.parent.relative_to(ROOT).parts)
        for p in (ROOT / "radiomap_drift").rglob("__init__.py")
    }
    assert set(re.findall(r'"(.+?)"', listed)) == folders


def test_every_survey_of_a_scenario_can_be_downloaded():
    for name in unroll.available():
        for shift in unroll.scenario(name)["shifts"].values():
            entry = archives.DOWNLOADS[shift["survey"]]
            assert entry["url"].startswith("https://") and len(entry["sha256"]) == 64


def test_the_rest_works_without_visibility_matching(tmp_path, one_floor):
    """Matching for missing APs is a block of its own: nothing else needs its files."""
    ignore = shutil.ignore_patterns("__pycache__", "missing_aps*")
    shutil.copytree(ROOT / "radiomap_drift", tmp_path / "radiomap_drift", ignore=ignore)
    for name in ("map", "test"):
        rows = [
            ",".join([f"{x},{y}", *("" if np.isnan(v) else f"{v:.0f}" for v in scan)])
            for (x, y), scan in zip(one_floor[f"{name}_xy"], one_floor[f"{name}_dbm"])
        ]
        head = "x,y," + ",".join(f"ap{i}" for i in range(12))
        (tmp_path / f"{name}.csv").write_text("\n".join([head, *rows]) + "\n")
    command = [sys.executable, "-B", "-m", "radiomap_drift.cli", "compare", "map.csv", "test.csv"]
    out = subprocess.run(
        [*command, "--draws", "100"], cwd=tmp_path, capture_output=True, text=True, check=True
    ).stdout
    assert "| heq_knn |" in out and "vcm" not in out
    source = [p for p in (ROOT / "radiomap_drift").rglob("*.py") if p.stem != "missing_aps"]
    assert not [p.name for p in source if "missing_aps" in p.read_text(encoding="utf-8")]
