"""
Deposit-based data ingestion pipeline.

Other users deposit one folder per completed VASP job (INCAR, POSCAR,
KPOINTS, POTCAR, OUTCAR) into a designated *drop directory*. This module
scans the drop directory incrementally, extracts a training-data row per
job (same extraction as :mod:`perfpredict.model.data_ingestion`), and
tidies the deposit area:

- every result is journalled in ``<drop>/_ledger.jsonl`` (append-only,
  fsynced per record, including the full training row) - the ledger is
  the source of truth
- the training CSV is rebuilt from the ledger after every ingest, so a
  torn, stale or deleted CSV is self-healing
- successful jobs are moved to ``<drop>/_processed/<job-id>/``
- failures are moved to ``<drop>/_failed/<job-id>/`` with a
  ``.failure_reason`` file
- the ledger also guarantees a job is never ingested twice, even if a
  directory move fails mid-run.

Only immediate subdirectories of the drop directory are scanned (no
recursion), which keeps the tool cheap enough to run on a login node.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from perfpredict.model.data_ingestion import (
    extract_vasp_row,
    normalize_vasp_row,
)
from perfpredict.utils.machine import MachineInfo

# Drop-dir entries with these prefixes are pipeline bookkeeping or hidden
# files, never deposits.
RESERVED_PREFIXES = ("_", ".")
LEDGER_NAME = "_ledger.jsonl"
PROCESSED_DIR = "_processed"
FAILED_DIR = "_failed"
FAILURE_REASON_FILE = ".failure_reason"

# Required deposit files per application (a future QE entry can be added).
REQUIRED_FILES = {
    "vasp": ("INCAR", "POSCAR", "KPOINTS", "POTCAR", "OUTCAR"),
}

# Folder names produced by scripts/deposit_vasp.py: <YYYYMMDD>_<content-hash>.
# Deposits following this convention keep the name as their job id.
DEPOSIT_NAME_RE = re.compile(r"^\d{8}_[0-9a-f]{6,}$")
HASH_CHARS = 8


def content_hash(job_dir: Path, name: str = "OUTCAR") -> str:
    """Short SHA-256 content hash of the job's OUTCAR (identity/dedupe key)."""
    digest = hashlib.sha256()
    with open(Path(job_dir) / name, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:HASH_CHARS]


# Per-app extraction and normalization hooks.
EXTRACTORS = {"vasp": extract_vasp_row}
NORMALIZERS = {"vasp": normalize_vasp_row}


@dataclass
class JobOutcome:
    """Result of processing one deposited job directory."""

    orig_name: str
    job_id: str | None = None
    status: str = "skipped"  # "processed" | "failed" | "skipped"
    reason: str | None = None


def discover_jobs(drop_dir: Path, ignore: Path | None = None) -> list[Path]:
    """
    Returns the deposited job directories: sorted immediate subdirectories
    of the drop directory, excluding reserved (``_``/``.``) entries and
    the ``ignore`` path (e.g. the training CSV living in the drop dir).
    Stray files are logged once and ignored.
    """
    ignore_resolved = ignore.resolve() if ignore else None
    jobs: list[Path] = []
    strays: list[str] = []
    for entry in sorted(Path(drop_dir).iterdir()):
        if entry.name.startswith(RESERVED_PREFIXES):
            continue
        if ignore_resolved and entry.resolve() == ignore_resolved:
            continue
        if entry.is_dir():
            jobs.append(entry)
        else:
            strays.append(entry.name)
    if strays:
        logging.warning(
            "Ignoring stray file(s) at the drop-dir root: %s", ", ".join(strays)
        )
    return jobs


def validate_job_dir(job_dir: Path, app: str = "vasp") -> str | None:
    """
    Returns ``None`` if the directory looks like a complete job deposit,
    else a human-readable reason string.
    """
    required = REQUIRED_FILES[app]
    missing: list[str] = []
    empty: list[str] = []
    for name in required:
        path = Path(job_dir) / name
        if not path.is_file():
            missing.append(name)
        elif path.stat().st_size == 0:
            empty.append(name)

    problems = []
    if missing:
        problems.append("missing " + ", ".join(missing))
    if empty:
        problems.append("empty " + ", ".join(empty))
    if problems:
        return (
            "not a complete job directory: "
            + "; ".join(problems)
            + "; expected files: "
            + ", ".join(required)
        )
    return None


def _sanitize_name(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._+-]+", "_", name).strip(".")
    return safe or "job"


def make_job_id(orig_name: str, now: datetime, dest_dir: Path) -> str:
    """
    Builds a collision-free job id that is unused inside ``dest_dir``
    (``__1``, ``__2``... suffixes on collision).

    Deposits created by ``scripts/deposit_vasp.py`` are already named
    ``<YYYYMMDD>_<content-hash>`` and keep that name; anything else gets
    ``<YYYYMMDDTHHMMSS>__<sanitized-name>``.
    """
    safe = _sanitize_name(orig_name)
    if DEPOSIT_NAME_RE.match(safe):
        base = safe
    else:
        stamp = now.strftime("%Y%m%dT%H%M%S")
        base = f"{stamp}__{safe}"
    job_id = base
    counter = 1
    while (Path(dest_dir) / job_id).exists():
        job_id = f"{base}__{counter}"
        counter += 1
    return job_id


def read_ledger_records(drop_dir: Path) -> list[dict]:
    """
    All ledger records in append (file) order. A malformed line (torn
    append from a hard kill) is skipped with a warning.
    """
    path = Path(drop_dir) / LEDGER_NAME
    records: list[dict] = []
    if not path.is_file():
        return records
    with open(path, "r") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                logging.warning("Ignoring malformed ledger line %d in %s", lineno, path)
                continue
            if isinstance(record, dict) and "orig_name" in record:
                records.append(record)
    return records


def load_ledger(drop_dir: Path) -> dict[str, dict]:
    """Ledger as ``{orig_name: last_record}``, for the skip/dedupe checks."""
    return {record["orig_name"]: record for record in read_ledger_records(drop_dir)}


def ledger_rows(drop_dir: Path) -> list[dict]:
    """
    Every training row ever ingested, from ``processed`` ledger records,
    in ingest order. The ledger - append-only and fsynced per record - is
    the source of truth; the CSV is derived from it.
    """
    return [
        record["row"]
        for record in read_ledger_records(drop_dir)
        if record.get("status") == "processed" and isinstance(record.get("row"), dict)
    ]


def append_ledger(drop_dir: Path, record: dict) -> None:
    """Appends one JSON record to the ledger and fsyncs it to disk."""
    path = Path(drop_dir) / LEDGER_NAME
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_training_csv(csv_path: Path, rows: list[dict]) -> None:
    """
    Materialize the full training CSV from ``rows`` via a temp file +
    atomic replace, so a crash mid-write can never leave a corrupt CSV.
    """
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = csv_path.with_name(csv_path.name + ".tmp")
    pd.DataFrame(rows).to_csv(tmp_path, index=False)
    os.replace(tmp_path, csv_path)


def rebuild_training_csv(drop_dir: Path, csv_path: Path) -> None:
    """
    Rewrite the training CSV from the ledger. Safe to run any time: after
    every ingest, after a torn write, or after the CSV is deleted outright.
    """
    rows = ledger_rows(drop_dir)
    if not rows:
        return
    write_training_csv(csv_path, rows)


def _move_into(job: Path, dest_dir: Path, job_id: str) -> bool:
    """Renames the job dir into ``dest_dir/<job_id>``. Returns success."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(job, dest_dir / job_id)
        return True
    except OSError as e:
        logging.warning(
            "Could not move %s into %s: %s (the ledger will prevent re-ingestion)",
            job,
            dest_dir.name,
            e,
        )
        return False


def _fail_job(
    job: Path, orig_name: str, reason: str, drop: Path, now: datetime
) -> JobOutcome:
    job_id = make_job_id(orig_name, now, drop / FAILED_DIR)
    append_ledger(
        drop,
        {
            "orig_name": orig_name,
            "job_id": job_id,
            "status": "failed",
            "reason": reason,
            "at": now.isoformat(),
        },
    )
    moved = _move_into(job, drop / FAILED_DIR, job_id)
    if moved:
        try:
            (drop / FAILED_DIR / job_id / FAILURE_REASON_FILE).write_text(reason + "\n")
        except OSError as e:
            logging.warning("Could not write failure reason for %s: %s", orig_name, e)
    return JobOutcome(
        orig_name=orig_name,
        job_id=job_id if moved else None,
        status="failed",
        reason=reason,
    )


def _process_job(
    job: Path,
    *,
    app: str,
    drop: Path,
    csv_path: Path,
    ledger: dict,
    known_hashes: dict,
    resources: dict,
    now: datetime,
    dry_run: bool,
) -> JobOutcome:
    orig_name = job.name

    if ledger.get(orig_name, {}).get("status") == "processed":
        return JobOutcome(
            orig_name=orig_name, status="skipped", reason="already ingested (ledger)"
        )

    reason = validate_job_dir(job, app)
    if reason:
        if dry_run:
            return JobOutcome(orig_name=orig_name, status="failed", reason=reason)
        return _fail_job(job, orig_name, reason, drop, now)

    # The OUTCAR hash identifies the job: the same run deposited under a
    # different folder name (or by another user) must not enter the CSV twice.
    try:
        digest = content_hash(job)
    except OSError as e:
        reason = f"could not hash OUTCAR: {e}"
        if dry_run:
            return JobOutcome(orig_name=orig_name, status="failed", reason=reason)
        return _fail_job(job, orig_name, reason, drop, now)
    if digest in known_hashes:
        return JobOutcome(
            orig_name=orig_name,
            status="skipped",
            reason=f"duplicate of {known_hashes[digest]}",
        )

    row, err = EXTRACTORS[app](str(job))
    if row is None:
        if dry_run:
            return JobOutcome(orig_name=orig_name, status="failed", reason=err)
        return _fail_job(job, orig_name, err, drop, now)

    if dry_run:
        known_hashes[digest] = orig_name
        return JobOutcome(orig_name=orig_name, status="processed")

    row = NORMALIZERS[app](row)
    job_id = make_job_id(orig_name, now, drop / PROCESSED_DIR)
    known_hashes[digest] = job_id
    row.update(resources)
    row.update(
        {
            "source_job": job_id,
            "source_dir": orig_name,
            "ingested_at": now.isoformat(),
        }
    )

    # Crash-safe order: the row is journalled to the ledger (fsynced)
    # *before* the CSV is rebuilt and *before* the directory moves. The
    # ledger is the source of truth, so anything the CSV lost to a crash
    # is regenerated on the next run; a failed move likewise only leaves
    # a leftover directory the next run skips.
    append_ledger(
        drop,
        {
            "orig_name": orig_name,
            "job_id": job_id,
            "status": "processed",
            "content_hash": digest,
            "row": row,
            "reason": None,
            "at": now.isoformat(),
        },
    )
    rebuild_training_csv(drop, csv_path)
    _move_into(job, drop / PROCESSED_DIR, job_id)
    return JobOutcome(orig_name=orig_name, job_id=job_id, status="processed")


def run_ingest(
    drop_dir: Path,
    *,
    app: str = "vasp",
    output: Path | None = None,
    dry_run: bool = False,
) -> list[JobOutcome]:
    """
    Scans ``drop_dir`` once and ingests every deposit.

    Args:
        drop_dir: The deposit directory (one job per immediate subfolder).
        app: Application kind, currently only ``"vasp"``.
        output: Training CSV path. Defaults to ``<drop_dir>/<app>_training_data.csv``
            (colocated with the deposits, not the CWD, so scheduled runs
            are location-independent).
        dry_run: Report what would happen without writing or moving anything.

    Returns one :class:`JobOutcome` per scanned deposit.
    """
    drop = Path(drop_dir)
    if not drop.is_dir():
        raise NotADirectoryError(f"Drop directory not found: {drop}")
    if app not in EXTRACTORS:
        raise ValueError(f"Unsupported app for ingestion: {app!r}")

    csv_path = Path(output) if output else drop / f"{app}_training_data.csv"

    mach = MachineInfo()
    resources = dict(mach.get_resources())
    resources["machine"] = mach.get_machine()

    ledger = load_ledger(drop)
    known_hashes = {
        record["content_hash"]: record.get("job_id") or record["orig_name"]
        for record in ledger.values()
        if record.get("status") == "processed" and record.get("content_hash")
    }
    jobs = discover_jobs(drop, ignore=csv_path)

    outcomes: list[JobOutcome] = []
    for job in jobs:
        outcomes.append(
            _process_job(
                job,
                app=app,
                drop=drop,
                csv_path=csv_path,
                ledger=ledger,
                known_hashes=known_hashes,
                resources=resources,
                now=datetime.now(timezone.utc),
                dry_run=dry_run,
            )
        )

    if not dry_run:
        # End-of-run materialization: covers the case where the CSV was
        # deleted or tampered with while there were no new deposits.
        rebuild_training_csv(drop, csv_path)
    return outcomes


def summarize(outcomes: list[JobOutcome]) -> str:
    """Human-readable run summary: counts plus one line per problem job."""
    counts = {"processed": 0, "failed": 0, "skipped": 0}
    for outcome in outcomes:
        counts[outcome.status] = counts.get(outcome.status, 0) + 1
    lines = [
        f"Scan: {counts['processed']} processed, "
        f"{counts['failed']} failed, {counts['skipped']} skipped"
    ]
    for outcome in outcomes:
        if outcome.status in ("failed", "skipped") and outcome.reason:
            lines.append(
                f"  {outcome.status.upper()} {outcome.orig_name}: {outcome.reason}"
            )
    return "\n".join(lines)
