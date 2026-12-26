"""Download the public data sets, check them and unpack what the readers need.

`downloads.json` has the address of every archive, the MD5 its publisher gives (UCI gives none for
UJIIndoorLoc, there it is that of my copy) and the SHA-256 of the copy my results come from.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

DOWNLOADS = json.loads(Path(__file__).with_name("downloads.json").read_text(encoding="utf-8"))
PIECE = 1 << 20


def is_intact(archive: Path, entry: dict) -> bool:
    sums = {"md5": hashlib.md5(), "sha256": hashlib.sha256()}
    with open(archive, "rb") as file:
        while piece := file.read(PIECE):
            for s in sums.values():
                s.update(piece)
    return all(s.hexdigest() == entry[name] for name, s in sums.items())


def extract(archive: Path, folder: Path, wanted: list[str]) -> int:
    """Only files whose path starts with one of `wanted`. Returns how many there were."""
    folder, count = folder.resolve(), 0
    with zipfile.ZipFile(archive) as z:
        members = [
            m for m in z.infolist() if not m.is_dir() and m.filename.startswith(tuple(wanted))
        ]
        for member in members:
            target = (folder / member.filename).resolve()
            if not target.is_relative_to(folder):
                raise ValueError(
                    f"{archive.name} wants to write outside its folder: {member.filename}"
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as packed, open(target, "wb") as file:
                shutil.copyfileobj(packed, file, PIECE)
            count += 1
    return count


def fetch(survey: str, data: Path, say: Callable[[str], None] = print) -> None:
    """The archive stays in `data`, so a second call only checks and unpacks it."""
    entry = DOWNLOADS[survey]
    archive = data / f"{survey}.zip"
    data.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        say(f"{survey}: downloading {entry['url']}")
        partial = archive.with_suffix(".part")
        urllib.request.urlretrieve(entry["url"], partial)
        partial.replace(archive)
    if not is_intact(archive, entry):
        raise ValueError(f"{archive} is not the archive my results come from (checksum differs)")
    say(f"{survey}: unpacked {extract(archive, data / survey, entry['members'])} files")
