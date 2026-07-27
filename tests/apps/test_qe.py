import pytest
import os
from perfpredict.apps.qe import QEPredict


@pytest.fixture
def qe_input_dir(tmp_path):
    input_dir = tmp_path / "qe_input"
    input_dir.mkdir()

    # Create a basic pw.x input file
    input_file = input_dir / "input.in"
    content = """
&control
    calculation = 'scf'
    outdir = './out'
    prefix = 'silicon'
/
&system
    ibrav = 2
    celldm(1) = 10.2 
    nat = 2
    ntyp = 1
    ecutwfc = 30.0
/
&electrons
/

ATOMIC_SPECIES
 Si    12.010   Si.UPF

K_POINTS automatic
2 2 2 0 0 0

ATOMIC_POSITIONS alat
Si 0.0 0.0 0.0
Si 0.25 0.25 0.25

CELL_PARAMETERS alat
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0

"""
    input_file.write_text(content)
    return str(input_dir)


def test_qe_predict_basic(qe_input_dir):
    # Use a file within the directory as input_file
    input_file = os.path.join(qe_input_dir, "input.in")
    predictor = QEPredict(input=input_file)

    assert predictor.num_atoms == 2
    assert predictor.ecutwfc == 30.0
    assert predictor.kmesh == [2, 2, 2]
    assert predictor.num_kpoints > 0
    assert predictor.cell_volume > 0
    assert predictor.num_g_vectors > 0


def test_qe_predict_calculation_tag(qe_input_dir):
    # Use a file within the directory as input_file
    input_file = os.path.join(qe_input_dir, "input.in")
    predictor = QEPredict(input=input_file)
    assert predictor.input_data.get("calculation") == "scf"


def test_qe_unsupported_file(tmp_path):
    # Since it now expects a file, we pass a non-existent file
    input_file = tmp_path / "qe_empty" / "nonexistent.in"
    predictor = QEPredict(input=str(input_file))
    assert predictor.input_file is None
    assert predictor.unsupported_calc is True


def test_qe_predict_alat_scaling(tmp_path):
    input_dir = tmp_path / "qe_alat"
    input_dir.mkdir()

    # Create input with alat units
    input_file = input_dir / "input.in"
    content = """
&system
    nat = 2
    ecutwfc = 30.0
    celldm(1) = 10.0
/
ATOMIC_POSITIONS alat
Si 0.0 0.0 0.0
Si 0.25 0.25 0.25

CELL_PARAMETERS alat
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
"""
    input_file.write_text(content)

    # Use a file within the directory as input_file
    input_file = os.path.join(input_dir, "input.in")
    predictor = QEPredict(input=input_file)
    # Volume for 10x10x10 cube should be 1000
    assert predictor.cell_volume == pytest.approx(1000.0)
    assert predictor.num_g_vectors > 0
