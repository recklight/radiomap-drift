import sys

import numpy as np
import pandas as pd
import pytest

from radiomap_drift import cli, own_data
from radiomap_drift.own_data import Layout, compare, read_sheet

FAST = {"draws": 300}


def as_frame(xy, dbm, **more):
    aps = pd.DataFrame(dbm, columns=[f"ap{i}" for i in range(dbm.shape[1])])
    return pd.concat([pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], **more}), aps], axis=1)


@pytest.fixture
def csvs(one_floor, tmp_path):
    """The second phone reads 20 dB lower, so HEQ should undo most of it."""
    loud = one_floor["map_dbm"]
    order = np.random.default_rng(0).permutation(len(loud))
    first, second, third = np.array_split(order, 3)
    tables = {
        "map": as_frame(one_floor["map_xy"][first], loud[first]),
        "no_shift": as_frame(one_floor["map_xy"][second], loud[second]),
        "scans": as_frame(one_floor["map_xy"][third], loud[third] - 20),
        "pool": as_frame(one_floor["map_xy"][second], loud[second] - 20).drop(columns=["x", "y"]),
    }
    for name, t in tables.items():
        t.to_csv(tmp_path / f"{name}.csv", index=False)
    return {name: str(tmp_path / f"{name}.csv") for name in tables}


def sheets(csvs):
    return {n: read_sheet(f, Layout(), located=n != "pool") for n, f in csvs.items()}


def test_empty_cells_and_the_mark_are_not_heard(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("x,y,a,b\n0,0,-50,\n1,0,100,-60\n", encoding="utf-8")
    sheet = read_sheet(path, Layout(unheard=100))
    assert np.isnan(sheet.dbm.to_numpy()).tolist() == [[False, True], [True, False]]
    assert sheet.place.tolist() == ["0.000,0.000@all", "1.000,0.000@all"]


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("x,y,a\n0,0,strong\n", "a should hold numbers"),
        ("x,y\n0,0\n", "no columns with levels"),
        ("a\n-50\n", "no column x, y"),
        ("x,y,a\n0,,-50\n", "no position"),
    ],
)
def test_a_file_it_cannot_use(tmp_path, text, problem):
    path = tmp_path / "a.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=problem):
        read_sheet(path, Layout())
    with pytest.raises(SystemExit, match=problem):  # one line instead of a traceback
        cli.main(["compare", str(path), str(path)])


@pytest.mark.parametrize(
    ("column", "hint"),
    [("0,-50,100", "--unheard"), ("0,-50,-200", "--unheard"), ("0,-50,7", "not an AP")],
)
def test_a_column_that_cannot_hold_levels_is_named(tmp_path, column, hint):
    path = tmp_path / "a.csv"
    rows = [f"{i},0,-60,{v}\n" for i, v in enumerate(column.split(","))]
    path.write_text("x,y,good,odd\n" + "".join(rows), encoding="utf-8")
    for located in (True, False):  # the pool is checked like the rest
        with pytest.raises(ValueError, match=f"odd holds .*{hint}") as caught:
            read_sheet(path, Layout(), located)
        assert "good" not in str(caught.value)
    read_sheet(path, Layout(unheard=float(column.split(",")[-1])))


def test_zero_and_minus_110_dbm_are_levels(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("x,y,a\n0,0,0\n1,0,-110\n", encoding="utf-8")
    assert read_sheet(path, Layout()).dbm["a"].tolist() == [0, -110]


def test_every_file_of_the_command_is_checked(csvs, tmp_path):
    marked = {}
    for name, path in csvs.items():
        marked[name] = str(tmp_path / f"marked_{name}.csv")
        pd.read_csv(path).fillna(100).assign(ap0=100).to_csv(marked[name], index=False)
    for wrong, path in marked.items():
        f = {**csvs, wrong: path}
        args = [f["map"], f["scans"], "--pool", f["pool"], "--no-shift", f["no_shift"]]
        with pytest.raises(SystemExit, match=f"marked_{wrong}.csv: ap0 holds 100"):
            cli.main(["compare", *args])


def test_heq_wins_back_a_constant_offset(csvs):
    s = sheets(csvs)
    found = compare(s["map"], s["scans"], s["pool"], s["no_shift"], **FAST)
    rows = found.table.set_index("method")
    assert found.cost["cost_m"] > 0.5 and found.cost["low_95"] > 0
    assert rows.loc["heq_knn", "verdict"] == "better" and rows.loc["heq_knn", "against"] == "knn"
    assert pd.isna(rows.loc["knn", "verdict"])


def test_without_scans_from_before_the_held_out_error_stands_in(csvs):
    s = sheets(csvs)
    found = compare(s["map"], s["scans"], **FAST)
    assert found.cost["without_m"] == found.facts["all"]["held_out_error_m"]
    assert "low_95" not in found.cost
    text = own_data.report(found)
    assert "held out of the map" in text and "There was no pool" in text


def test_aps_the_later_file_lacks_were_not_heard(csvs):
    s = sheets(csvs)
    s["scans"].dbm = pd.DataFrame({"new": np.full(len(s["scans"].dbm), -50.0)})
    found = compare(s["map"], s["scans"], **FAST)
    centre = s["map"].xy.mean(axis=0)
    away = np.linalg.norm(s["scans"].xy - centre, axis=1)
    assert found.facts["all"]["silent"] == len(away)
    for m in ("knn", "coral_knn", "ot_knn"):
        np.testing.assert_allclose(found.errors[m], away)


def test_every_floor_has_its_own_map(csvs, tmp_path):
    for name in ("map", "scans"):
        t = pd.read_csv(csvs[name])
        levels = [c for c in t if c.startswith("ap")]
        above = t.assign(floor="upper", **{c: t[c] + 5 for c in levels})
        both = [t.assign(floor="ground"), above]
        if name == "map":
            both.append(t.assign(floor="attic"))
        pd.concat(both).to_csv(tmp_path / f"two_{name}.csv", index=False)
    layout = Layout(floor="floor")
    s = {n: read_sheet(tmp_path / f"two_{n}.csv", layout) for n in ("map", "scans")}
    found = compare(s["map"], s["scans"], **FAST)
    assert list(found.facts) == ["ground", "upper"]
    assert found.left_out == [("map", "attic", len(s["map"].dbm) // 3)]
    assert len(set(s["scans"].place)) == 2 * len(set(sheets(csvs)["scans"].place))
    one = compare(*[sheets(csvs)[n] for n in ("map", "scans")], **FAST)
    half = len(one.errors["knn"])
    np.testing.assert_allclose(found.errors["heq_knn"][:half], one.errors["heq_knn"])
    assert "rows of map left out, no scans to locate" in own_data.report(found)


def on_floors(csvs, tmp_path, floors_of):
    """The files again with a floor column, each repeated for every floor it is given."""
    for name, floors in floors_of.items():
        t = pd.read_csv(csvs[name])
        parts = [t.assign(floor=f) for f in floors]
        pd.concat(parts).to_csv(tmp_path / f"floors_{name}.csv", index=False)
    layout = Layout(floor="floor")
    return {
        n: read_sheet(tmp_path / f"floors_{n}.csv", layout, located=n != "pool") for n in floors_of
    }


def test_floors_without_a_map_are_reported(csvs, tmp_path):
    s = on_floors(csvs, tmp_path, {"map": [1], "scans": [1, 2], "pool": [1, 3], "no_shift": [1, 2]})
    found = compare(s["map"], s["scans"], s["pool"], s["no_shift"], **FAST)
    each = {n: len(s[n].dbm) // 2 for n in ("scans", "pool", "no_shift")}
    assert found.left_out == [
        ("scans", "2", each["scans"]), ("pool", "3", each["pool"]), ("no shift", "2", each["no_shift"]),
    ]  # fmt: skip
    text = own_data.report(found)
    places = len(set(s["scans"].place)) // 2
    assert f"Floor 2: {each['scans']} rows of scans left out, not on the map" in text
    assert (
        f"| scans | floors_scans.csv | {2 * each['scans']} | {each['scans']} | {places} |" in text
    )
    assert len(found.errors["knn"]) == each["scans"]


def test_a_file_without_any_gap_is_pointed_out(csvs):
    """As DLULIB, which writes -100 dBm for an AP that was not heard."""
    s = sheets(csvs)
    for name in ("map", "scans"):
        s[name].dbm.iloc[0, 0] = np.nan
    assert "--unheard" not in own_data.report(compare(s["map"], s["scans"], **FAST))
    s["scans"].dbm = s["scans"].dbm.fillna(-100)
    text = own_data.report(compare(s["map"], s["scans"], **FAST))
    assert "In scans.csv every AP is heard in every scan" in text


def test_the_cost_compares_the_same_floors(csvs, tmp_path):
    """The upper floor is far worse. If only its scans counted after the shift, the cost would be
    that of the floor and not that of the shift."""
    s = on_floors(csvs, tmp_path, {"map": [1, 2], "scans": [1, 2], "no_shift": [1]})
    upper = s["scans"].floor == "2"
    s["scans"].dbm = s["scans"].dbm.mask(np.broadcast_to(upper[:, None], s["scans"].dbm.shape))
    both = compare(s["map"], s["scans"], None, s["no_shift"], **FAST)
    alone = sheets(csvs)
    one = compare(alone["map"], alone["scans"], None, alone["no_shift"], **FAST)
    for part in ("with_m", "without_m", "cost_m"):
        assert both.cost[part] == pytest.approx(one.cost[part])
    assert both.cost["floors"] == ["1"]
    assert "On floor 1, the only one with scans without a shift" in own_data.report(both)
    assert "only one with" not in own_data.report(one)


def test_a_floor_is_the_same_however_the_file_writes_it(csvs, tmp_path):
    s = on_floors(csvs, tmp_path, {"map": [1, 2], "scans": [1.0, 2.0], "pool": ["1", "B1"]})
    s["scans"] = on_floors(csvs, tmp_path, {"scans": [1.0, 2.5]})["scans"]
    assert sorted(set(s["scans"].floor)) == ["1", "2.5"]
    assert sorted(set(s["pool"].floor)) == ["1", "B1"] and sorted(set(s["map"].floor)) == ["1", "2"]
    assert list(compare(s["map"], s["scans"], s["pool"], **FAST).facts) == ["1"]


def test_a_scan_without_a_floor_is_refused(csvs, tmp_path):
    t = pd.read_csv(csvs["scans"]).assign(floor=1)
    t.loc[3, "floor"] = np.nan
    t.to_csv(tmp_path / "gap.csv", index=False)
    with pytest.raises(ValueError, match="gap.csv: a scan has no floor"):
        read_sheet(tmp_path / "gap.csv", Layout(floor="floor"))


def test_command_with_pool_report_and_table(csvs, tmp_path, capsys):
    for name in ("map", "scans", "pool"):
        t = pd.read_csv(csvs[name])
        t.assign(spot=[f"spot {i // 3}" for i in range(len(t))]).to_csv(csvs[name], index=False)
    report, numbers = tmp_path / "r.md", tmp_path / "r.csv"
    args = ["compare", csvs["map"], csvs["scans"], "--pool", csvs["pool"], "--place", "spot"]
    cli.main([*args, "--draws", "200", "--report", str(report), "--table", str(numbers)])
    assert not capsys.readouterr().out
    text = report.read_text(encoding="utf-8")
    assert "| pool | pool.csv |" in text and "| heq_knn |" in text
    assert f"{len(pd.read_csv(csvs['pool']))} in the pool" in text
    assert {"knn", "heq_knn", "zscore_knn", "coral_knn", "ot_knn"} <= set(
        pd.read_csv(numbers)["method"]
    )
    cli.main([*args, "--draws", "200"])
    assert "What the shift costs KNN" in capsys.readouterr().out


def test_few_places_get_errors_but_no_verdict(csvs):
    s = sheets(csvs)
    for name in ("scans", "no_shift"):
        places = sorted(set(s[name].place))
        for size in (9, 10):
            few = np.isin(s[name].place, places[:size])
            cut = own_data.ScanFile(
                f"{size}.csv", s[name].xy[few], s[name].dbm[few], s[name].floor[few], s[name].place[few]
            )  # fmt: skip
            files = {**s, name: cut}
            found = compare(*(files[n] for n in ("map", "scans", "pool", "no_shift")), **FAST)
            enough = size == own_data.FEWEST_PLACES
            assert ("low_95" in found.cost) == enough
            text = own_data.report(found)
            assert ("too few places for an interval" in text) != enough
            if name == "scans":
                assert ("verdict" in found.table) == enough
                assert ("no intervals and no verdicts" in text) != enough
                assert np.isfinite(found.table["mean_error_m"]).all()


@pytest.mark.parametrize("scans", [0, 1])
def test_a_pool_too_small_for_a_covariance_is_named(csvs, scans):
    s = sheets(csvs)
    s["pool"] = own_data.ScanFile(
        "p.csv", None, s["pool"].dbm[:scans], s["pool"].floor[:scans], None
    )
    with pytest.raises(ValueError, match="p.csv has .* scans? to adapt to; CORAL needs at least 2"):
        compare(s["map"], s["scans"], s["pool"], **FAST)


def test_a_map_of_one_point_is_refused(csvs):
    s = sheets(csvs)
    m = s["map"]
    here = m.place == m.place[0]
    one = own_data.ScanFile("one.csv", m.xy[here], m.dbm[here], m.floor[here], m.place[here])
    with pytest.raises(ValueError, match="one.csv has a single point"):
        compare(one, s["scans"], s["pool"], **FAST)


def test_networks_with_one_seed(csvs, monkeypatch):
    backbone = pytest.importorskip("radiomap_drift.networks.backbone")
    monkeypatch.setattr(backbone, "MOST_EPOCHS", 3)
    s = sheets(csvs)
    found = compare(s["map"], s["scans"], s["pool"], networks=True, seeds=1, **FAST)
    rows = found.table.set_index("method")
    assert rows.loc["adabn_mlp", "against"] == "mlp" and rows.loc["mlp", "against"] == "knn"
    assert np.isfinite(rows["mean_error_m"]).all()
    assert "1 seeds" in own_data.report(found)


def test_networks_without_torch_say_what_to_install(csvs, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    for name in [m for m in sys.modules if m.startswith("radiomap_drift.networks")]:
        monkeypatch.delitem(sys.modules, name)
    with pytest.raises(SystemExit, match="pip install"):
        cli.main(["compare", csvs["map"], csvs["scans"], "--networks"])
