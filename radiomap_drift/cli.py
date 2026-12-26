"""The command `radiomap-drift`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__, own_data, runner, scoring, stress
from .scenarios import unroll
from .surveys import DEFAULT_FOLDER, Library, archives

OUTCOMES = Path("outcomes")


def download(args) -> None:
    for survey in args.survey or archives.DOWNLOADS:
        archives.fetch(survey, args.data)


def _refuse_unknown(kind: str, wanted: list[str] | None, there, scenario: str) -> None:
    unknown = [name for name in wanted or [] if name not in there]
    if unknown:
        raise ValueError(
            f"{scenario} has no {kind} {', '.join(unknown)}; there are {', '.join(there) or 'none'}"
        )


def run(args) -> None:
    scenario, library = unroll.scenario(args.scenario), Library(args.data)
    _refuse_unknown("shift", args.shift, scenario["shifts"], args.scenario)
    _refuse_unknown("check", args.check, scenario.get("checks", {}), args.scenario)
    if args.shift and "methods" not in scenario:
        raise ValueError(f"{args.scenario} runs by --check, not by --shift")
    if "methods" in scenario and not args.check:
        runner.run(args.scenario, library, args.runs, args.shift)
    if "checks" in scenario:
        stress.make_runs(stress.Desk(args.scenario, args.runs, library), args.check)


def score(args) -> None:
    checks = unroll.scenario(args.scenario).get("checks", {})
    _refuse_unknown("check", args.check, checks, args.scenario)
    desk = stress.Desk(args.scenario, args.runs, Library(args.data))
    tables = {}
    if "scoring" in desk.scenario and not args.check:
        print(f"{args.scenario}: main tables")
        tables = scoring.main_tables(desk.shifts, desk.rules)
    tables |= stress.side_tables(desk, args.check)
    folder = args.out / args.scenario
    scoring.write(tables, folder)
    print(f"{len(tables)} tables in {folder}")
    if (OUTCOMES / args.scenario).is_dir():
        for name in tables:
            print(f"  {name}: {scoring.unlike(OUTCOMES / args.scenario, folder, name)}")


def compare(args) -> None:
    layout = own_data.Layout(args.x, args.y, args.floor, args.place, args.unheard)
    mapped, scans = (own_data.read_sheet(path, layout) for path in (args.map, args.scans))
    pool = own_data.read_sheet(args.pool, layout, located=False) if args.pool else None
    no_shift = own_data.read_sheet(args.no_shift, layout) if args.no_shift else None
    found = own_data.compare(
        mapped,
        scans,
        pool,
        no_shift,
        networks=args.networks,
        seeds=args.seeds,
        margin=args.margin,
        draws=args.draws,
    )
    if args.table:
        found.table.to_csv(args.table, index=False)
    if args.report:
        args.report.write_text(own_data.report(found), encoding="utf-8")
    else:
        sys.stdout.write(own_data.report(found))


def arguments() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(
        prog="radiomap-drift",
        description="What a change of phone, of facing or of time costs Wi-Fi positioning on a "
        "radio map, and what unsupervised adaptation wins back.",
    )
    top.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = top.add_subparsers(required=True, metavar="command")

    def command(function, text: str) -> argparse.ArgumentParser:
        added = commands.add_parser(function.__name__, help=text, description=text)
        added.set_defaults(does=function)
        return added

    p = command(download, "download the public data sets, check and unpack them")
    p.add_argument("survey", nargs="*", help=f"some of {', '.join(archives.DOWNLOADS)}; or all")
    p.add_argument("--data", type=Path, default=DEFAULT_FOLDER, help="folder for the data")

    for function, text in (
        (run, "locate the scans of a scenario with every method; what is there is not run again"),
        (score, "score the stored positions, write the tables and compare them with outcomes/"),
    ):
        p = command(function, text)
        p.add_argument("scenario", choices=unroll.available())
        p.add_argument("--data", type=Path, default=DEFAULT_FOLDER, help="folder with the data")
        p.add_argument("--runs", type=Path, default=Path("runs"), help="folder of the positions")
        p.add_argument("--check", nargs="+", help="only these checks of the scenario")
        if function is run:
            p.add_argument("--shift", nargs="+", help="only these shifts")
        else:
            p.add_argument(
                "--out", type=Path, default=Path("rescored"), help="folder for the tables"
            )

    p = command(compare, "do the same comparison on your own scans")
    p.add_argument("map", type=Path, help="CSV with the scans the map is made of")
    p.add_argument("scans", type=Path, help="CSV with later scans; their positions only score")
    p.add_argument("--pool", type=Path, help="unlabelled later scans to adapt on (default: SCANS)")
    p.add_argument(
        "--no-shift", type=Path, help="more scans taken like the map, to price the shift"
    )
    p.add_argument("--x", default="x", help="column with x in metres")
    p.add_argument("--y", default="y", help="column with y in metres")
    p.add_argument("--floor", help="column with the floor; every floor gets its own map")
    p.add_argument("--place", help="column naming the place (default: the position to 1 mm)")
    p.add_argument("--unheard", type=float, help="number that marks an AP that was not heard")
    p.add_argument("--networks", action="store_true", help="also the MLP, AdaBN and TENT (PyTorch)")
    p.add_argument("--seeds", type=int, choices=range(1, 6), default=5, help="networks per method")
    p.add_argument("--margin", type=float, default=0.5, help="metres that matter to you")
    p.add_argument("--draws", type=int, default=own_data.DRAWS, help="bootstrap draws")
    p.add_argument("--report", type=Path, help="write the report here instead of printing it")
    p.add_argument("--table", type=Path, help="also write the numbers to this CSV")
    return top


def main(argv: list[str] | None = None) -> None:
    args = arguments().parse_args(argv)
    try:
        args.does(args)
    except (ValueError, FileNotFoundError) as problem:
        raise SystemExit(f"radiomap-drift: {problem}") from problem
    except ModuleNotFoundError as missing:
        if missing.name != "torch":
            raise
        raise SystemExit("the networks need PyTorch: pip install '.[networks]'") from missing


if __name__ == "__main__":
    main()
