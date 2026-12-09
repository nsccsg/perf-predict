"""
CLI for the deposit-based data ingestion pipeline (``perfpredict-ingest``).

Users deposit one folder per completed VASP job (INCAR, POSCAR, KPOINTS,
POTCAR, OUTCAR) into the drop directory; each run of this tool ingests
whatever is currently sitting there and tidies up. See
:mod:`perfpredict.model.ingest_pipeline` for the pipeline semantics.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from perfpredict.__version__ import __version__
from perfpredict.model.ingest_pipeline import run_ingest, summarize
from perfpredict.utils.machine import MachineInfo


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="perfpredict-ingest",
        description=(
            "Ingest deposited VASP job folders (one folder per job, containing "
            "INCAR, POSCAR, KPOINTS, POTCAR and OUTCAR) into a training-data "
            "CSV. Successful jobs move to <drop>/_processed/, failures to "
            "<drop>/_failed/ with a .failure_reason file."
        ),
    )
    parser.add_argument(
        "-V", "--version", action="version", version="%(prog)s " + __version__
    )
    parser.add_argument(
        "drop_dir",
        type=Path,
        help="Deposit directory to scan (immediate subdirectories only).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Training CSV to append rows to "
            "(default: <drop_dir>/vasp_training_data.csv)."
        ),
    )
    parser.add_argument(
        "--machine",
        type=str,
        default=None,
        help=(
            "Override the auto-detected HPC machine profile recorded with each "
            "row (e.g. asp2a). Unknown names are rejected."
        ),
    )
    parser.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        help="Report what would happen without writing or moving anything.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    if args.machine:
        # Validate up front, then pin the profile process-wide so the
        # MachineInfo() construction deeper in the call stack uses it.
        MachineInfo.set_override(args.machine)

    try:
        outcomes = run_ingest(
            args.drop_dir,
            output=args.output,
            dry_run=args.dry_run,
        )
    except (NotADirectoryError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    prefix = "[dry-run] " if args.dry_run else ""
    print(prefix + summarize(outcomes))

    return 1 if any(o.status == "failed" for o in outcomes) else 0


if __name__ == "__main__":
    sys.exit(main())
