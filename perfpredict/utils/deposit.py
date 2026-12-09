"""
Deposit VASP job files into a drop directory.

Copies the five job files (INCAR, POSCAR, KPOINTS, POTCAR, OUTCAR) from a
completed job folder into a destination (drop) folder, under a new
subfolder named ``<YYYYMMDD>_<outhash>``, where the hash comes from the
OUTCAR content - so the same job always maps to the same folder, and
re-depositing simply refreshes it. Deposits are owner-only; the drop
directory's ACL decides who else may read them. No data is extracted
here.

    from perfpredict.utils.deposit import deposit_vasp_job

    result = deposit_vasp_job("/scratch/jobs/si_run1", "/project/deposits")
    print("deposited at", result.path)  # e.g. /project/deposits/20261208_a3f2b1c9

The same operation is available as a standalone script for users without
a PerfPredict install: ``scripts/deposit_vasp.py`` (a test keeps the two
in sync).
"""

from __future__ import annotations

import hashlib
import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

REQUIRED_FILES = ("INCAR", "POSCAR", "KPOINTS", "POTCAR", "OUTCAR")
HASH_CHARS = 8

DEPOSIT_DIR_MODE = 0o700
DEPOSIT_FILE_MODE = 0o600


class DepositValidationError(ValueError):
    """The job folder is not a complete VASP deposit.

    ``problems`` lists the individual issues (e.g. ``"missing OUTCAR"``).
    """

    def __init__(self, job_dir: Path, problems: list[str]):
        self.job_dir = job_dir
        self.problems = problems
        super().__init__(
            f"{job_dir} is not a complete VASP job folder: " + "; ".join(problems)
        )


@dataclass
class DepositResult:
    """Outcome of a deposit call."""

    path: Path  # the deposit folder (freshly written)
    content_hash: str  # short SHA-256 of the OUTCAR (identity/dedupe key)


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
        path = Path(job_dir) / name
        if not path.is_file():
            problems.append(f"missing {name}")
        elif path.stat().st_size == 0:
            problems.append(f"empty {name}")
    return problems


def deposit_vasp_job(
    job_dir: Path | str,
    to: Path | str,
    *,
    now: datetime | None = None,
) -> DepositResult:
    """
    Validate a completed VASP job folder and copy it into a drop directory
    under the content-addressed name ``<YYYYMMDD>_<outhash8>`` (the
    depositor's local date).

    If something already sits at that name it is removed and rewritten;
    normally that just refreshes the same job's previous (possibly
    half-written) deposit.

    Args:
        job_dir: Directory of the completed job (INCAR, POSCAR, KPOINTS,
            POTCAR, OUTCAR).
        to: Drop directory maintained by the PerfPredict maintainers.
            Created if missing.
        now: Timestamp override (mainly for testing); defaults to the
            depositor's current local date for the folder name.

    Returns:
        A :class:`DepositResult` pointing at the freshly written deposit.

    Raises:
        NotADirectoryError: ``job_dir`` does not exist.
        DepositValidationError: required files missing or empty; nothing
            is copied.
    """
    job_dir = Path(job_dir)
    to = Path(to)

    if not job_dir.is_dir():
        raise NotADirectoryError(f"not a directory: {job_dir}")

    problems = check_job_dir(job_dir)
    if problems:
        raise DepositValidationError(job_dir, problems)

    digest = outcar_hash(job_dir / "OUTCAR")
    stamp = (now or datetime.now().astimezone()).strftime("%Y%m%d")
    dest = to / f"{stamp}_{digest}"

    to.mkdir(parents=True, exist_ok=True)
    try:
        if dest.is_symlink() or dest.is_file():
            dest.unlink()  # replaces file/symlink occupants without touching their targets
        elif dest.is_dir():
            shutil.rmtree(dest)
        dest.mkdir()
        for name in REQUIRED_FILES:
            shutil.copyfile(job_dir / name, dest / name)
            os.chmod(dest / name, DEPOSIT_FILE_MODE)
        os.chmod(dest, DEPOSIT_DIR_MODE)
    except OSError:
        shutil.rmtree(dest, ignore_errors=True)  # leave no half-deposit behind
        raise

    return DepositResult(path=dest, content_hash=digest)
