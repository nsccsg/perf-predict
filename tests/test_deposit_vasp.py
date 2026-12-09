"""Tests for the standalone deposit script given to job contributors."""

import importlib.util
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "deposit_vasp", _ROOT / "scripts" / "deposit_vasp.py"
)
deposit_vasp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(deposit_vasp)

from perfpredict.utils.deposit import (  # noqa: E402
    DepositValidationError,
    deposit_vasp_job,
)
from perfpredict.utils import deposit as pkg_deposit  # noqa: E402

FILE_CONTENTS = {
    "INCAR": "ENCUT = 400\n",
    "KPOINTS": "Automatic mesh\n0\nGamma\n1 1 1\n0 0 0",
    "POSCAR": (
        "Si test\n1.0\n10.0 0.0 0.0\n0.0 10.0 0.0\n0.0 0.0 10.0\nSi\n2\n"
        "Direct\n0.0 0.0 0.0\n0.25 0.25 0.25\n"
    ),
    "POTCAR": "ZVAL = 4.0\nENMAX = 300.0\n",
    "OUTCAR": "fake outcar contents\n",
}


@pytest.fixture
def job_dir(tmp_path):
    job = tmp_path / "my_job"
    job.mkdir()
    for name, text in FILE_CONTENTS.items():
        (job / name).write_text(text)
    return job


def _fixed_now(monkeypatch, module):
    """Pin the deposit date so folder names are predictable in tests."""

    class _FixedDatetime:
        @staticmethod
        def now(tz=None):
            return datetime(2026, 12, 8, tzinfo=timezone.utc)

    monkeypatch.setattr(module, "datetime", _FixedDatetime)


# --- standalone script ---------------------------------------------------------


def test_deposit_creates_dated_hashed_folder(tmp_path, job_dir):
    drop = tmp_path / "drop"

    rc = deposit_vasp.main([str(job_dir), "--to", str(drop)])

    assert rc == 0
    deposits = list(drop.iterdir())
    assert len(deposits) == 1
    assert re.fullmatch(r"\d{8}_[0-9a-f]{8}", deposits[0].name)
    assert sorted(p.name for p in deposits[0].iterdir()) == sorted(FILE_CONTENTS)


def test_hash_is_deterministic(tmp_path, job_dir):
    first = deposit_vasp.outcar_hash(job_dir / "OUTCAR")
    second = deposit_vasp.outcar_hash(job_dir / "OUTCAR")
    assert first == second
    assert len(first) == 8

    (job_dir / "OUTCAR").write_text("different run\n")
    assert deposit_vasp.outcar_hash(job_dir / "OUTCAR") != first


def test_incomplete_job_is_rejected(tmp_path, job_dir):
    (job_dir / "OUTCAR").unlink()
    (job_dir / "POTCAR").write_text("")
    drop = tmp_path / "drop"

    rc = deposit_vasp.main([str(job_dir), "--to", str(drop)])

    assert rc == 1
    assert not drop.exists()  # nothing created


def test_redeposit_refreshes_the_same_folder(tmp_path, job_dir, monkeypatch):
    _fixed_now(monkeypatch, deposit_vasp)
    drop = tmp_path / "drop"
    assert deposit_vasp.main([str(job_dir), "--to", str(drop)]) == 0
    deposit = next(drop.iterdir())

    rc = deposit_vasp.main([str(job_dir), "--to", str(drop)])

    assert rc == 0
    assert len(list(drop.iterdir())) == 1
    assert sorted(p.name for p in deposit.iterdir()) == sorted(FILE_CONTENTS)


def test_overwrites_previous_partial_attempt(tmp_path, job_dir):
    """A half-written folder from a killed run sits at the target name;
    re-depositing replaces it cleanly."""
    stamp = datetime.now().astimezone().strftime("%Y%m%d")
    digest = deposit_vasp.outcar_hash(job_dir / "OUTCAR")
    stub = tmp_path / "drop" / f"{stamp}_{digest}"
    stub.mkdir(parents=True)
    (stub / "INCAR").write_text(FILE_CONTENTS["INCAR"])  # copy died here

    rc = deposit_vasp.main([str(job_dir), "--to", str(tmp_path / "drop")])

    assert rc == 0
    assert deposit_vasp.outcar_hash(stub / "OUTCAR") == digest
    assert len(list((tmp_path / "drop").iterdir())) == 1


def test_replaces_symlink_at_target_name_without_touching_its_target(tmp_path, job_dir):
    """A symlink (even one pointing at a directory) at the slot is unlinked
    as a link; only a real directory is ever recursed into and removed."""
    stamp = datetime.now().astimezone().strftime("%Y%m%d")
    digest = deposit_vasp.outcar_hash(job_dir / "OUTCAR")
    target = tmp_path / "drop" / "someones_real_folder"
    target.mkdir(parents=True)
    (target / "keepme.txt").write_text("important")
    (tmp_path / "drop" / f"{stamp}_{digest}").symlink_to(target)

    rc = deposit_vasp.main([str(job_dir), "--to", str(tmp_path / "drop")])

    assert rc == 0
    slot = tmp_path / "drop" / f"{stamp}_{digest}"
    assert slot.is_dir() and not slot.is_symlink()
    assert deposit_vasp.outcar_hash(slot / "OUTCAR") == digest
    assert (target / "keepme.txt").read_text() == "important"


def test_missing_job_dir_errors(tmp_path):
    assert deposit_vasp.main([str(tmp_path / "nope"), "--to", str(tmp_path)]) == 2


# --- permissions ----------------------------------------------------------------


def _deposit_under_private_umask(private_source, deposit, drop):
    """Run a deposit as a 'private' user would: umask 077, job files 600."""
    old_umask = os.umask(0o077)
    try:
        if private_source:
            os.chmod(job := private_source, 0o700)
            for f in job.iterdir():
                os.chmod(f, 0o600)
        return deposit(drop)
    finally:
        os.umask(old_umask)


def _assert_owner_only(dest):
    assert dest.stat().st_mode & 0o777 == 0o700
    for f in dest.iterdir():
        assert f.stat().st_mode & 0o777 == 0o600


def test_script_deposit_is_owner_only(tmp_path, job_dir):
    drop = tmp_path / "drop"

    _deposit_under_private_umask(
        job_dir, lambda d: deposit_vasp.main([str(job_dir), "--to", str(d)]), drop
    )

    _assert_owner_only(next(drop.iterdir()))


def test_api_deposit_is_owner_only(tmp_path, job_dir):
    drop = tmp_path / "drop"

    result = _deposit_under_private_umask(
        job_dir, lambda d: deposit_vasp_job(job_dir, d), drop
    )

    _assert_owner_only(result.path)


# --- package API ----------------------------------------------------------------


def test_api_deposits_into_content_addressed_folder(tmp_path, job_dir):
    drop = tmp_path / "drop"

    result = deposit_vasp_job(job_dir, drop)

    assert re.fullmatch(r"\d{8}_[0-9a-f]{8}", result.path.name)
    assert result.content_hash == result.path.name.split("_")[1]
    assert sorted(p.name for p in result.path.iterdir()) == sorted(FILE_CONTENTS)

    again = deposit_vasp_job(job_dir, drop)
    assert again.path == result.path
    assert len(list(drop.iterdir())) == 1


def test_api_raises_validation_error_listing_problems(tmp_path, job_dir):
    (job_dir / "OUTCAR").unlink()
    (job_dir / "POTCAR").write_text("")
    drop = tmp_path / "drop"

    with pytest.raises(DepositValidationError) as excinfo:
        deposit_vasp_job(job_dir, drop)

    assert excinfo.value.problems == ["empty POTCAR", "missing OUTCAR"]
    assert not drop.exists()


def test_api_raises_for_missing_job_dir(tmp_path):
    with pytest.raises(NotADirectoryError):
        deposit_vasp_job(tmp_path / "nope", tmp_path / "drop")


def test_api_honours_now_override(tmp_path, job_dir):
    result = deposit_vasp_job(
        job_dir, tmp_path / "drop", now=datetime(2025, 1, 2, tzinfo=timezone.utc)
    )
    assert result.path.name.startswith("20250102_")


# --- drift protection -------------------------------------------------------------


def test_standalone_script_stays_in_sync_with_package_api(tmp_path, job_dir):
    """scripts/deposit_vasp.py duplicates the logic on purpose; this test
    pins the two implementations together."""
    assert deposit_vasp.REQUIRED_FILES == pkg_deposit.REQUIRED_FILES
    assert deposit_vasp.HASH_CHARS == pkg_deposit.HASH_CHARS
    assert deposit_vasp.DEPOSIT_DIR_MODE == pkg_deposit.DEPOSIT_DIR_MODE
    assert deposit_vasp.DEPOSIT_FILE_MODE == pkg_deposit.DEPOSIT_FILE_MODE
    assert deposit_vasp.outcar_hash(job_dir / "OUTCAR") == pkg_deposit.outcar_hash(
        job_dir / "OUTCAR"
    )
    assert deposit_vasp.check_job_dir(job_dir) == pkg_deposit.check_job_dir(job_dir)
