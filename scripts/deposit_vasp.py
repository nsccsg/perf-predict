#!/usr/bin/env python3
"""
Deposit a completed VASP job into a drop directory.

Checks the job folder is complete, then copies its five files (INCAR,
POSCAR, KPOINTS, POTCAR, OUTCAR) into the drop directory under a new
folder named ``<YYYYMMDD>_<outhash>`` (hash of the OUTCAR - the same job
always lands in the same folder, so re-depositing just refreshes it).
Deposits are owner-only; the drop directory's ACL decides who else may
read them. Nothing is extracted - you are done after depositing. Single
file, standard library only, no install needed.

Usage:
    python deposit_vasp.py /path/to/completed_job --to /path/to/drop-dir

With perfpredict installed, the same operation is available as an API:
    from perfpredict.utils.deposit import deposit_vasp_job
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

REQUIRED_FILES = ("INCAR", "POSCAR", "KPOINTS", "POTCAR", "OUTCAR")
HASH_CHARS = 8

DEPOSIT_DIR_MODE = 0o700
DEPOSIT_FILE_MODE = 0o600


def outcar_hash(outcar: Path) -> str:
    """First chars of the SHA-256 of the OUTCAR, read in chunks."""
    digest = hashlib.sha256()
    with open(outcar, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:HASH_CHARS]


def check_job_dir(job_dir: Path) -> list[str]:
    """Returns a list of human-readable problems (empty means valid)."""
    problems = []
    for name in REQUIRED_FILES:
        path = job_dir / name
        if not path.is_file():
            problems.append(f"missing {name}")
        elif path.stat().st_size == 0:
            problems.append(f"empty {name}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="deposit_vasp.py",
        description=(
            "Copy a completed VASP job (INCAR, POSCAR, KPOINTS, POTCAR, "
            "OUTCAR) into a PerfPredict drop directory. No installation or "
            "data extraction happens on your side."
        ),
    )
    parser.add_argument(
        "job_dir", type=Path, help="Directory of the completed VASP job."
    )
    parser.add_argument(
        "--to",
        type=Path,
        required=True,
        help="Drop directory provided by the PerfPredict maintainers.",
    )
    args = parser.parse_args(argv)

    job_dir = args.job_dir
    if not job_dir.is_dir():
        print(f"error: not a directory: {job_dir}", file=sys.stderr)
        return 2

    problems = check_job_dir(job_dir)
    if problems:
        print(
            f"Deposit rejected: {job_dir} is not a complete VASP job folder:",
            file=sys.stderr,
        )
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        print(f"Required files: {', '.join(REQUIRED_FILES)}", file=sys.stderr)
        return 1

    digest = outcar_hash(job_dir / "OUTCAR")
    stamp = datetime.now().astimezone().strftime("%Y%m%d")
    deposit_name = f"{stamp}_{digest}"
    dest = args.to / deposit_name

    try:
        args.to.mkdir(parents=True, exist_ok=True)
        if dest.is_symlink() or dest.is_file():
            dest.unlink()  # replaces file/symlink occupants without touching their targets
        elif dest.is_dir():
            shutil.rmtree(dest)
        dest.mkdir()
        for name in REQUIRED_FILES:
            shutil.copyfile(job_dir / name, dest / name)
            os.chmod(dest / name, DEPOSIT_FILE_MODE)
        os.chmod(dest, DEPOSIT_DIR_MODE)
    except OSError as e:
        shutil.rmtree(dest, ignore_errors=True)
        print(f"error: deposit failed, nothing was kept: {e}", file=sys.stderr)
        return 2

    print(f"Deposited to {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
