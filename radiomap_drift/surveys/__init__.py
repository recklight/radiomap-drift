"""One reader per public data set, all returning `radiomap.ScanTable`.

A reader opens the folder its archive was unpacked to. `only` maps a column of `ScanTable.about` to the
values that are wanted; a reader may use it to leave files closed, and rows that do not match can
still come back. The rows are picked in `scenarios.unroll`.
"""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

from ..radiomap import ScanTable

DEFAULT_FOLDER = Path("data")


class Library:
    """Reads surveys below `data` and keeps the last one open, since several shifts share one."""

    def __init__(self, data: str | Path = DEFAULT_FOLDER, folders: dict[str, Path] | None = None):
        self.data = Path(data)
        self.folders = folders or {}  # surveys that are kept somewhere else
        self._last: tuple | None = None

    def open(self, survey: str, only: dict | None = None) -> ScanTable:
        wanted = (survey, repr(only))
        if self._last is None or self._last[0] != wanted:
            self._last = None  # let go of the old one before the next is read
            folder = Path(self.folders.get(survey, self.data / survey))
            if not folder.is_dir():
                raise FileNotFoundError(f"{folder} is missing; `radiomap-drift download` fills it")
            scans = import_module(f"{__name__}.{survey}").read(folder, only or {})
            self._last = (wanted, scans)
        return self._last[1]
