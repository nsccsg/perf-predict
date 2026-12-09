import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from perfpredict.model.data_ingestion import ingest_data
from perfpredict.model.ingest_pipeline import (
    LEDGER_NAME,
    discover_jobs,
    make_job_id,
    run_ingest,
    validate_job_dir,
)

# Same synthetic OUTCAR as tests/model/test_data_ingestion.py::test_parse_outcar_cpu
FAKE_OUTCAR = """
    running 32 mpi-ranks, with 1 threads/rank, on 4 nodes

    Iteration      1( 10 )
    LOOP: real time 10.0

    FORLOC real time 1.0

    LOOP+ real time 20.0
"""

OUTCAR_NO_TIMING = """
    running 32 mpi-ranks, with 1 threads/rank, on 4 nodes
"""

FILE_CONTENTS = {
    "INCAR": "ENCUT = 400\nISPIN = 2\nLHFCALC = .TRUE.\n",
    "KPOINTS": "Automatic mesh\n0\nMonkhorst-Pack\n2 2 2\n0 0 0",
    "POSCAR": (
        "Si test\n1.0\n10.0 0.0 0.0\n0.0 10.0 0.0\n0.0 0.0 10.0\nSi\n2\n"
        "Direct\n0.0 0.0 0.0\n0.25 0.25 0.25\n"
    ),
    "POTCAR": "ZVAL = 4.0\nENMAX = 300.0\n",
    "OUTCAR": FAKE_OUTCAR,
}


def make_job(parent: Path, name: str, *, omit=(), overrides=None) -> Path:
    """
    Creates a deposit folder with a valid VASP job, minus/overridden files.

    The OUTCAR gets a job-specific comment line by default so that distinct
    jobs have distinct content hashes (the ingest pipeline dedupes by hash).
    Pass an explicit OUTCAR override to simulate duplicate deposits.
    """
    job = parent / name
    job.mkdir(parents=True)
    contents = dict(FILE_CONTENTS)
    contents["OUTCAR"] = FAKE_OUTCAR + f"# deposit: {name}\n"
    contents.update(overrides or {})
    for fname, text in contents.items():
        if fname in omit:
            continue
        (job / fname).write_text(text)
    return job


def read_ledger(drop: Path) -> list[dict]:
    path = drop / LEDGER_NAME
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# --- validation and discovery -------------------------------------------------


def test_validate_names_missing_and_empty_files(tmp_path):
    job = make_job(tmp_path, "job1", omit=("INCAR", "POTCAR"))
    (job / "KPOINTS").write_text("")  # empty

    reason = validate_job_dir(job)
    assert reason is not None
    for fname in ("INCAR", "POTCAR", "KPOINTS"):
        assert fname in reason


def test_validate_accepts_complete_job(tmp_path):
    job = make_job(tmp_path, "job1")
    assert validate_job_dir(job) is None


def test_discover_skips_reserved_and_stray_entries(tmp_path, caplog):
    make_job(tmp_path, "job_b")
    make_job(tmp_path, "job_a")
    (tmp_path / "_processed").mkdir()
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "notes.txt").write_text("hello")
    (tmp_path / "vasp_training_data.csv").write_text("N_at\n")

    # The training CSV living in the drop dir is not reported as a stray file.
    with caplog.at_level("WARNING"):
        jobs = discover_jobs(tmp_path, ignore=tmp_path / "vasp_training_data.csv")
    assert [p.name for p in jobs] == ["job_a", "job_b"]
    assert "notes.txt" in caplog.text
    assert "vasp_training_data.csv" not in caplog.text


# --- end-to-end pipeline ------------------------------------------------------


def test_happy_path_end_to_end(tmp_path):
    drop = tmp_path / "drop"
    drop.mkdir()
    make_job(drop, "si_test")

    outcomes = run_ingest(drop)

    assert [(o.status, o.orig_name) for o in outcomes] == [("processed", "si_test")]

    df = pd.read_csv(drop / "vasp_training_data.csv")
    assert len(df) == 1
    row = df.iloc[0]
    assert row["loop_time"] == 1.0  # 10.0 electronic-loop time / 10 steps
    assert row["nproc"] == 32
    assert row["is_hybrid"] == 1 and row["is_spin_polarized"] == 1  # ints, not bools
    assert row["algo"] == 1  # NORMAL label numeric-encoded
    assert row["source_dir"] == "si_test"
    assert row["source_job"].endswith("__si_test")
    assert row["ingested_at"]
    assert row["machine"]

    outcome = outcomes[0]
    moved = drop / "_processed" / outcome.job_id
    assert moved.is_dir()
    assert not (drop / "si_test").exists()

    # The ledger is the source of truth: it carries the full row.
    ledger = read_ledger(drop)
    assert len(ledger) == 1
    record = ledger[0]
    assert record["orig_name"] == "si_test"
    assert record["job_id"] == outcome.job_id
    assert record["status"] == "processed"
    assert len(record["content_hash"]) == 8
    assert record["row"]["loop_time"] == 1.0
    assert record["row"]["source_dir"] == "si_test"


def test_csv_is_regenerated_from_ledger(tmp_path):
    """The CSV is a derived view: corrupt or delete it, and the next
    ingest rebuilds every row from the ledger."""
    drop = tmp_path / "drop"
    drop.mkdir()
    make_job(drop, "job_a")
    run_ingest(drop)
    make_job(drop, "job_b")
    run_ingest(drop)
    csv = drop / "vasp_training_data.csv"

    # Corrupt the view the way a kill mid-append would, and delete one row's
    # worth too, then ingest a third job.
    with open(csv, "a") as f:
        f.write('286,210,"trunc\n')
    make_job(drop, "job_c")
    outcomes = run_ingest(drop)
    assert [o.status for o in outcomes] == ["processed"]

    df = pd.read_csv(csv)  # parses cleanly again
    assert list(df["source_dir"]) == ["job_a", "job_b", "job_c"]

    # Even total CSV loss heals.
    csv.unlink()
    run_ingest(drop)
    assert len(pd.read_csv(csv)) == 3


def test_deposit_named_folder_keeps_its_name(tmp_path):
    drop = tmp_path / "drop"
    drop.mkdir()
    make_job(drop, "20261208_deadbeef")

    outcomes = run_ingest(drop)

    assert outcomes[0].status == "processed"
    assert outcomes[0].job_id == "20261208_deadbeef"
    assert (drop / "_processed" / "20261208_deadbeef").is_dir()


def test_same_outcar_deposited_twice_is_skipped(tmp_path):
    """The same job under different folder names must not enter the CSV twice."""
    drop = tmp_path / "drop"
    drop.mkdir()
    make_job(drop, "20261208_deadbeef")
    make_job(drop, "renamed_by_accident", overrides={"OUTCAR": FAKE_OUTCAR})
    # Make both jobs carry the identical OUTCAR (the dedupe key).
    (drop / "20261208_deadbeef" / "OUTCAR").write_text(FAKE_OUTCAR)

    outcomes = run_ingest(drop)

    assert [o.status for o in outcomes] == ["processed", "skipped"]
    assert "duplicate of 20261208_deadbeef" in outcomes[1].reason
    df = pd.read_csv(drop / "vasp_training_data.csv")
    assert len(df) == 1

    # And it stays skipped on later runs (hash comes from the ledger).
    second = run_ingest(drop)
    assert [o.status for o in second] == ["skipped"]
    df = pd.read_csv(drop / "vasp_training_data.csv")
    assert len(df) == 1


def test_outcar_without_timing_goes_to_failed(tmp_path):
    drop = tmp_path / "drop"
    drop.mkdir()
    make_job(drop, "bad_timing", overrides={"OUTCAR": OUTCAR_NO_TIMING})

    outcomes = run_ingest(drop)

    assert [o.status for o in outcomes] == ["failed"]
    assert "no timing" in outcomes[0].reason
    assert not (drop / "vasp_training_data.csv").exists()

    failed_dir = drop / "_failed" / outcomes[0].job_id
    assert failed_dir.is_dir()
    assert "no timing" in (failed_dir / ".failure_reason").read_text()

    ledger = read_ledger(drop)
    assert ledger[0]["status"] == "failed"


def test_unsupported_calculation_fails_instead_of_zero_row(tmp_path):
    drop = tmp_path / "drop"
    drop.mkdir()
    make_job(drop, "gw_job", overrides={"INCAR": "ALGO = GW\nENCUT = 400\n"})

    outcomes = run_ingest(drop)

    assert [o.status for o in outcomes] == ["failed"]
    assert "unsupported" in outcomes[0].reason
    assert not (drop / "vasp_training_data.csv").exists()


def test_ledger_prevents_duplicate_rows(tmp_path):
    drop = tmp_path / "drop"
    drop.mkdir()
    make_job(drop, "si_test")
    first = run_ingest(drop)
    assert first[0].status == "processed"

    # A same-named folder reappears (failed move, or user re-deposits it).
    make_job(drop, "si_test")
    second = run_ingest(drop)

    assert [o.status for o in second] == ["skipped"]
    df = pd.read_csv(drop / "vasp_training_data.csv")
    assert len(df) == 1


def test_job_id_collision_gets_suffix(tmp_path):
    now = datetime(2026, 12, 8, 10, 30, 0, tzinfo=timezone.utc)
    first = make_job_id("user job", now, tmp_path)
    assert first == "20261208T103000__user_job"
    (tmp_path / first).mkdir()
    second = make_job_id("user job", now, tmp_path)
    assert second == "20261208T103000__user_job__1"


def test_dry_run_touches_nothing(tmp_path):
    drop = tmp_path / "drop"
    drop.mkdir()
    make_job(drop, "si_test")
    make_job(drop, "bad_timing", overrides={"OUTCAR": OUTCAR_NO_TIMING})

    outcomes = run_ingest(drop, dry_run=True)

    assert sorted(o.status for o in outcomes) == ["failed", "processed"]
    assert (drop / "si_test").is_dir()
    assert (drop / "bad_timing").is_dir()
    assert not (drop / "vasp_training_data.csv").exists()
    assert not (drop / LEDGER_NAME).exists()
    assert not (drop / "_processed").exists()
    assert not (drop / "_failed").exists()


def test_header_written_once_and_custom_output(tmp_path):
    drop = tmp_path / "drop"
    drop.mkdir()
    out = tmp_path / "elsewhere" / "rows.csv"

    make_job(drop, "job_a")
    run_ingest(drop, output=out)
    make_job(drop, "job_b")
    run_ingest(drop, output=out)

    text = out.read_text().splitlines()
    assert text[0].count(",") == text[-1].count(",")  # same column count
    assert len([line for line in text if line.startswith("N_at,")]) == 1
    df = pd.read_csv(out)
    assert len(df) == 2
    assert set(df["source_dir"]) == {"job_a", "job_b"}


def test_missing_drop_dir_raises(tmp_path):
    with pytest.raises(NotADirectoryError):
        run_ingest(tmp_path / "nope")


# --- legacy entry point regression --------------------------------------------


def test_legacy_ingest_data_uses_input_arg(tmp_path, monkeypatch):
    """The old args.input_dir AttributeError must be gone (docs still cite it)."""
    drop = tmp_path / "static_tree"
    drop.mkdir()
    make_job(drop, "si_test")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "sys.argv", ["run_dataingestion.py", "--app", "vasp", "--input", str(drop)]
    )

    ingest_data()

    df = pd.read_csv(tmp_path / "vasp_training_data.csv")
    assert len(df) == 1
    assert df.iloc[0]["loop_time"] == 1.0
