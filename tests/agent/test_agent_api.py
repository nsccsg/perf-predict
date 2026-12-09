"""Tests for the programmatic API behind the MCP servers."""

import pytest

from perfpredict.agent.api import predict_resources


@pytest.fixture
def vasp_input_dir(tmp_path):
    input_dir = tmp_path / "vasp_input"
    input_dir.mkdir()
    (input_dir / "INCAR").write_text("ENCUT = 400\nISPIN = 2\nLHFCALC = .TRUE.\n")
    (input_dir / "KPOINTS").write_text(
        "Automatic mesh\n0\nMonkhorst-Pack\n2 2 2\n0 0 0"
    )
    (input_dir / "POSCAR").write_text(
        "Si test\n1.0\n10.0 0.0 0.0\n0.0 10.0 0.0\n0.0 0.0 10.0\nSi\n2\n"
        "Direct\n0.0 0.0 0.0\n0.25 0.25 0.25\n"
    )
    (input_dir / "POTCAR").write_text("ZVAL = 4.0\nENMAX = 300.0\n")
    return str(input_dir)


def test_predict_resources_quick_mode(vasp_input_dir):
    """The mode string must reach VASPPredict.predict(mode) unchanged; a
    non-string argument used to raise 'Invalid mode' for every call."""
    rec = predict_resources(
        app="vasp", input_path=vasp_input_dir, mode="quick", machine="asp2a"
    )

    assert rec.app == "vasp"
    assert rec.mode == "quick"
    assert rec.machine == "asp2a"
    # This tiny hybrid job gets a CPU-only recommendation; what matters is
    # that a complete ResourceRecommendation came back without the mode
    # check blowing up inside predict().
    assert rec.cpu_cores is not None and rec.cpu_cores >= 1
    assert rec.command_cpu and "vasp" in rec.command_cpu
    assert rec.metadata["num_atoms"] == 2
    assert rec.metadata["is_hybrid"] is True


def test_predict_resources_invalid_mode(vasp_input_dir):
    with pytest.raises(ValueError, match="Invalid mode"):
        predict_resources(app="vasp", input_path=vasp_input_dir, mode="performance")


def test_predict_resources_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        predict_resources(app="vasp", input_path=str(tmp_path / "nope"))


def test_predict_resources_unsupported_app(vasp_input_dir):
    with pytest.raises(ValueError, match="Unsupported app"):
        predict_resources(app="gromacs", input_path=vasp_input_dir)
