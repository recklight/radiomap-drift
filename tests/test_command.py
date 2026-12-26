"""`run` and `score` from the command line, on a made-up survey."""

import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from radiomap_drift import cli
from radiomap_drift.scenarios import unroll


@pytest.fixture
def small(two_phones, tmp_path, monkeypatch):
    """The main scenario with one shift of two phones and few draws, in an empty folder."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "Library", lambda data: SimpleNamespace(open=lambda *a: two_phones))
    whole = unroll.scenario

    def scenario(name):
        found = whole(name)
        role = {"part": "$part", "phone": "$used"}
        found["shifts"] = {
            "phones": {
                "survey": "made_up",
                "for_each": {"part": ["test", "train"], "used": ["Q"]},
                "name": "{part}, P to {used}",
                "map": {"part": "train", "phone": "P"},
                "pool": role,
                "test": role,
                "no_shift": {"part": "test", "phone": "P"},
            }
        }
        if "scoring" in found:
            found["scoring"] |= {"draws": 200, "versions": {"whole": {}}}
        return found

    monkeypatch.setattr(unroll, "scenario", scenario)
    return tmp_path


def test_run_and_score_the_main_scenario(small, monkeypatch, capsys):
    backbone = pytest.importorskip("radiomap_drift.networks.backbone")
    monkeypatch.setattr(backbone, "MOST_EPOCHS", 2)
    cli.main(["run", "adaptation"])
    assert capsys.readouterr().out.count("phones: ") == 2
    cli.main(["run", "adaptation"])  # everything is there
    assert not capsys.readouterr().out
    cli.main(["score", "adaptation", "--out", "outcomes"])
    capsys.readouterr()
    cli.main(["score", "adaptation"])
    said = capsys.readouterr().out.splitlines()
    assert sum(line.endswith(": the same") for line in said) == 8
    table = pd.read_csv(small / "rescored" / "adaptation" / "mean_errors.csv")
    assert len(table) == 13 and table["mean_error_m"].between(0, 11).all()
    cli.main(["score", "stress", "--check", "other_margins"])
    assert (small / "rescored" / "stress" / "other_margins.csv").exists()


@pytest.mark.parametrize("command", ["run", "score"])
def test_a_misspelt_check_is_an_error(small, command):
    with pytest.raises(SystemExit, match="stress has no check poolcuts; there are .*pool_cuts"):
        cli.main([command, "stress", "--check", "poolcuts"])
    with pytest.raises(SystemExit, match="adaptation has no check pool_cuts; there are none"):
        cli.main([command, "adaptation", "--check", "pool_cuts"])


def test_a_misspelt_shift_is_an_error(small):
    with pytest.raises(SystemExit, match="adaptation has no shift phone; there are phones"):
        cli.main(["run", "adaptation", "--shift", "phone"])
    with pytest.raises(SystemExit, match="stress runs by --check"):
        cli.main(["run", "stress", "--shift", "phones"])


def test_checks_that_need_no_run_do_not_ask_for_torch(small, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch", None)
    cli.main(["run", "stress", "--check", "other_margins"])
    assert "nothing to run" in capsys.readouterr().out
