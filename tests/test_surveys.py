import hashlib
import zipfile

import numpy as np
import pandas as pd
import pytest

from radiomap_drift.surveys import (
    Library,
    archives,
    dlulib,
    tampere,
    tuji_2023,
    uji_lib,
    ujiindoorloc,
    uminho,
)


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(",".join(map(str, r)) + "\n" for r in rows), encoding="utf-8")


def test_tuji_names_the_phones_and_keeps_the_parts_apart(tmp_path):
    folder = tmp_path / "DATASET"
    write(folder / "Device_labels.csv", [("Label", "Device"), (1, "S20"), (2, "A12")])
    write(folder / "Coordinates_training.csv", [(1.0, 2.0, 0, 0, 0, 1), (1.5, 2.0, 0, 0, 0, 2)])
    write(folder / "RSS_training.csv", [(-50, 100), (100, -70)])
    write(folder / "Coordinates_testing.csv", [(1.2, 2.0, 0, 0, 0, 2)])
    write(folder / "RSS_testing.csv", [(-60, 100)])
    scans = tuji_2023.read(tmp_path, {})
    assert scans.about["phone"].tolist() == ["S20", "A12", "A12"]
    assert scans.about["part"].tolist() == ["train", "train", "test"]
    assert scans.about["place"].tolist()[2] == "1.200,2.000"
    np.testing.assert_array_equal(scans.dbm, [[-50, np.nan], [np.nan, -70], [-60, np.nan]])


def collection(folder, month, file, points, floor=3):
    """One scan per point; the number of the point is in the middle of the scan number."""
    base = folder / "db" / f"{month:02d}"
    write(base / f"{file}crd.csv", [(x, y, floor) for x, y, _ in points])
    write(base / f"{file}ids.csv", [(f"{month:02d}{0:03d}{p:03d}{1:02d}",) for *_, p in points])
    write(base / f"{file}rss.csv", [(-40 - i, 100) for i in range(len(points))])


def test_lib_takes_the_facing_from_the_order_of_the_visits(tmp_path):
    collection(tmp_path, 2, "trn01", [(0, 0, 1), (2, 0, 2), (0, 0, 3), (2, 0, 4)])
    collection(tmp_path, 2, "tst04", [(0, 0, 1), (0, 0, 2)])
    scans = uji_lib.read(tmp_path, {})
    of_file = scans.about.groupby("file")["faces"].apply(list)
    assert of_file["trn01"] == ["up", "up", "down", "down"]
    assert of_file["tst04"] == ["left", "right"]
    assert np.isnan(scans.dbm[:, 1]).all()


def test_lib_opens_only_the_files_that_are_wanted(tmp_path):
    for month, file in ((2, "trn01"), (25, "trn01"), (25, "trn02"), (25, "tst06"), (25, "tst01")):
        collection(tmp_path, month, file, [(0, 0, 1)])
    scans = uji_lib.read(tmp_path, {"phone": ["S3"], "file": ["trn01", "tst01", "trn02"]})
    assert scans.about[["month", "file"]].to_numpy().tolist() == [
        [2, "trn01"],
        [25, "trn01"],
        [25, "tst01"],
    ]
    with pytest.raises(ValueError, match="no scans"):
        uji_lib.read(tmp_path, {"phone": ["S99"]})


def test_uminho_reads_the_sparse_lines_and_halves_each_visit(tmp_path):
    folder = tmp_path / "UM_DSI_DB_v1.1.0_full" / "data"
    write(folder / "coords_info.csv", [("A1", 0.0, 0.0), ("A2", 3.6, 0.0)])
    day = folder / "site_surveys" / "2019-06-11"
    write(day / "coordinates.csv", [(0.0, 0.0, 0)] * 20 + [(3.6, 0.0, 0)] * 20)
    write(day / "rssis.csv", [("b:-50", "a:-70")] + [("a:-60",)] * 38 + [("",)])
    scans = uminho.read(tmp_path, {})
    assert scans.about.groupby(["place", "half"]).size().tolist() == [10, 10, 10, 10]
    np.testing.assert_array_equal(scans.dbm[0], [-70, -50])  # columns in the order of the names
    assert np.isnan(scans.dbm[-1]).all()


def test_ujiindoorloc_is_scaled_to_metres_on_the_ground(tmp_path):
    folder = tmp_path / "UJIndoorLoc"
    head = ["WAP001", "WAP002", "LONGITUDE", "LATITUDE", "FLOOR", "BUILDINGID", "PHONEID"]
    north = 4_865_000.0  # Web Mercator
    write(folder / "trainingData.csv", [head, (-50, 100, 0.0, north, 1, 0, 13)])
    write(folder / "validationData.csv", [head, (100, -60, 100.0, north, 1, 0, 20)])
    scans = ujiindoorloc.read(tmp_path, {})
    assert scans.about["part"].tolist() == ["train", "later"]
    assert scans.xy[1, 0] - scans.xy[0, 0] == pytest.approx(100 / np.cosh(north / 6378137))
    assert scans.xy[1, 0] == pytest.approx(76.6, abs=0.1)
    assert np.isnan(scans.dbm[0, 1])


def dlulib_books(folder, rows):
    """Workbooks of three floors; `rows` are those of floor 1: phone, point, level."""
    for number in (1, 2, 3):
        base = folder / "DATASET_DLULIB" / f"DLULIB_Floor_{number}"
        base.mkdir(parents=True)
        here = rows if number == 1 else [("P", 1, -50)]
        table = pd.DataFrame(here, columns=["Smartphones", "ID_RP", "AP1"])
        table = table.assign(X=table["ID_RP"] * 1.2, Y=0.0, AP2=-60)
        table.to_excel(base / f"Training_DLULIB_Floor{number}_All_20.xlsx", index=False)
        table.to_excel(base / f"Testing_DLULIB_Floor{number}.xlsx", index=False)


def test_dlulib_minus_100_is_a_reading_unless_asked_otherwise(tmp_path):
    dlulib_books(tmp_path, [("P", 1, -100), ("Q", 1, -50)])
    assert dlulib.read(tmp_path, {}).dbm[0, 0] == -100
    scans = dlulib.read(tmp_path, {"unheard": [-100]})
    assert np.isnan(scans.dbm[0, 0]) and scans.dbm[1, 0] == -50


def test_dlulib_phones_that_share_points_form_a_crew(tmp_path):
    # P and R have no point in common, but both share one with Q
    dlulib_books(
        tmp_path, [("P", 1, -50), ("Q", 1, -50), ("Q", 2, -50), ("R", 2, -50), ("S", 3, -50)]
    )
    about = dlulib.read(tmp_path, {}).about
    crew = about[about["floor"] == 1].groupby("phone")["crew"].unique().str[0]
    assert crew["P"] == crew["Q"] == crew["R"] != crew["S"]


def test_tampere_has_the_height_as_floor_and_the_day(tmp_path):
    folder = tmp_path / "FINGERPRINTING_DB"
    for tag, phone in (("Training", "LGE D625"), ("Test", "Nexus 5")):
        write(folder / f"{tag}_coordinates_21Aug17.csv", [(1.0, 2.0, 3.7)])
        write(folder / f"{tag}_rss_21Aug17.csv", [(100, -80)])
        write(folder / f"{tag}_device_21Aug17.csv", [(phone,)])
        write(folder / f"{tag}_date_21Aug17.csv", [("2017-02-01 10:00:00",)])
    scans = tampere.read(tmp_path, {})
    assert scans.about.loc[1, ["part", "height", "phone", "day"]].tolist() == [
        "test",
        3.7,
        "Nexus 5",
        "2017-02-01",
    ]


def test_library_names_the_command_that_fills_a_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError, match="radiomap-drift download"):
        Library(tmp_path).open("tuji_2023")


def test_library_keeps_the_last_survey_open(tmp_path, monkeypatch):
    (tmp_path / "tampere").mkdir()
    calls = []
    monkeypatch.setattr(tampere, "read", lambda folder, only: calls.append(only) or object())
    library = Library(tmp_path)
    assert library.open("tampere") is library.open("tampere")
    library.open("tampere", {"part": ["test"]})
    assert calls == [{}, {"part": ["test"]}]


def packed(path, members):
    with zipfile.ZipFile(path, "w") as z:
        for name, text in members.items():
            z.writestr(name, text)
    data = path.read_bytes()
    return {"md5": hashlib.md5(data).hexdigest(), "sha256": hashlib.sha256(data).hexdigest()}


def test_an_archive_is_checked_and_only_the_listed_files_are_unpacked(tmp_path, monkeypatch):
    sums = packed(tmp_path / "small.zip", {"data/a.csv": "1", "tool/run.py": "2", "data/": ""})
    entry = {**sums, "url": "unused", "members": ["data/"]}
    monkeypatch.setitem(archives.DOWNLOADS, "small", entry)
    archives.fetch("small", tmp_path, say=lambda text: None)
    assert [p.name for p in (tmp_path / "small").rglob("*") if p.is_file()] == ["a.csv"]
    monkeypatch.setitem(archives.DOWNLOADS, "small", {**entry, "sha256": "0" * 64})
    with pytest.raises(ValueError, match="checksum"):
        archives.fetch("small", tmp_path, say=lambda text: None)


def test_an_archive_cannot_write_outside_its_folder(tmp_path):
    packed(tmp_path / "bad.zip", {"data/../../escaped.txt": "x"})
    with pytest.raises(ValueError, match="outside"):
        archives.extract(tmp_path / "bad.zip", tmp_path / "deep" / "bad", ["data/"])
    assert not (tmp_path / "escaped.txt").exists()
