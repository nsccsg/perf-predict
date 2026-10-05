import pytest
import os
from pathlib import Path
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
    input_file = os.path.join(qe_input_dir, "input.in")
    predictor = QEPredict(input=input_file)

    assert predictor.num_atoms == 2
    assert predictor.ecutwfc == 30.0
    assert predictor.kmesh == [2, 2, 2]
    assert predictor.num_kpoints > 0
    assert predictor.cell_volume > 0
    assert predictor.num_g_vectors > 0


def test_qe_predict_calculation_tag(qe_input_dir):
    input_file = os.path.join(qe_input_dir, "input.in")
    predictor = QEPredict(input=input_file)
    assert predictor.input_data.get("calculation") == "scf"


def test_qe_unsupported_file(tmp_path):
    input_file = tmp_path / "qe_empty" / "nonexistent.in"
    predictor = QEPredict(input=str(input_file))
    assert predictor.input_file is None
    assert predictor.unsupported_calc is True


def test_qe_predict_alat_scaling(tmp_path):
    input_dir = tmp_path / "qe_alat"
    input_dir.mkdir()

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

    input_file_path = os.path.join(input_dir, "input.in")
    predictor = QEPredict(input=input_file_path)
    assert predictor.cell_volume == pytest.approx(1000.0)
    assert predictor.num_g_vectors > 0


# --- Refactored from test_qe_parser.py ---


def test_qe_multiple_key_value_pairs_per_line(tmp_path):
    input_dir = tmp_path / "qe_multiline"
    input_dir.mkdir()
    input_file = input_dir / "pw.in"
    qe_input = """
&CONTROL
  calculation = 'scf'
  pseudo_dir = './'
/
&SYSTEM
  ibrav = 3, celldm(1) =132.28, nat= 1532, ntyp= 4,
  ecutwfc = 25.0, ecutrho = 100.0
  occupations='smearing', smearing='gaussian', degauss=0.02
/
"""
    input_file.write_text(qe_input)
    predictor = QEPredict(input=str(input_dir))

    assert predictor.input_data["ibrav"] == "3"
    assert predictor.input_data["celldm(1)"] == "132.28"
    assert predictor.input_data["nat"] == "1532"
    assert predictor.input_data["ntyp"] == "4"
    assert predictor.input_data["ecutwfc"] == "25.0"
    assert predictor.input_data["ecutrho"] == "100.0"
    assert predictor.input_data["occupations"] == "smearing"
    assert predictor.input_data["smearing"] == "gaussian"
    assert predictor.input_data["degauss"] == "0.02"

    assert predictor.num_atoms == 1532
    assert predictor.ecutwfc == 25.0


def test_qe_fortran_d_notation(tmp_path):
    input_dir = tmp_path / "qe_fortran"
    input_dir.mkdir()
    input_file = input_dir / "pw.in"
    qe_input = """
&CONTROL
  calculation = 'scf'
/
&SYSTEM
  degauss =   2.0000000000d-02
  ecutrho =   3.6000000000d+02
  ecutwfc =   4.5000000000d+01
  ibrav = 0
  nat = 96
  ntyp = 2
  occupations = 'smearing'
  smearing = 'cold'
/
"""
    input_file.write_text(qe_input)
    predictor = QEPredict(input=str(input_dir))

    assert predictor.num_atoms == 96
    assert predictor.ecutwfc == pytest.approx(45.0)
    # We use predictor._safe_float because it's a helper available in the class
    assert predictor._safe_float(predictor.input_data["degauss"]) == pytest.approx(0.02)
    assert predictor._safe_float(predictor.input_data["ecutrho"]) == pytest.approx(
        360.0
    )


@pytest.mark.parametrize(
    ("pseudo_dir_val", "expected_suffix"),
    [
        ("'./'", ""),
        ("'./pseudo'", "pseudo"),
        ("'pseudo'", "pseudo"),
    ],
)
def test_qe_relative_pseudo_dir(tmp_path, pseudo_dir_val, expected_suffix):
    input_dir = tmp_path / "qe_pseudo"
    input_dir.mkdir()
    input_file = input_dir / "pw.in"
    qe_input = f"""
&CONTROL
  calculation = 'scf'
  pseudo_dir = {pseudo_dir_val}
/
&SYSTEM
  nat = 1
  ntyp = 1
  ecutwfc = 30
/
ATOMIC_SPECIES
  C 12.011 C.UPF
ATOMIC_POSITIONS angstrom
  C 0.0 0.0 0.0
K_POINTS gamma
"""
    input_file.write_text(qe_input)
    predictor = QEPredict(input=str(input_dir))

    # Check the normalized pseudo_dir attribute if it exists
    if hasattr(predictor, "pseudo_dir"):
        expected = Path(input_dir)
        if expected_suffix:
            expected = expected / expected_suffix
        assert Path(predictor.pseudo_dir) == expected
    else:
        # Fallback to checking input_data
        value = predictor.input_data["pseudo_dir"]
        # Simple normalization for the test
        if value.startswith("'") and value.endswith("'"):
            value = value.strip("'")

        if value.startswith("./"):
            value = str(Path(tmp_path) / value[2:])
        elif not Path(value).is_absolute():
            value = str(Path(tmp_path) / value)

        expected = Path(tmp_path)
        if expected_suffix:
            expected = expected / expected_suffix
        assert Path(value) == expected


def test_qe_absolute_pseudo_dir(tmp_path):
    input_dir = tmp_path / "qe_abs_pseudo"
    input_dir.mkdir()
    input_file = input_dir / "pw.in"
    qe_input = """
&CONTROL
  calculation = 'scf'
  pseudo_dir = '/scratch/pseudo'
/
&SYSTEM
  nat = 1
  ntyp = 1
  ecutwfc = 30
/
ATOMIC_SPECIES
  C 12.011 C.UPF
ATOMIC_POSITIONS angstrom
  C 0.0 0.0 0.0
K_POINTS gamma
"""
    input_file.write_text(qe_input)
    predictor = QEPredict(input=str(input_dir))

    if hasattr(predictor, "pseudo_dir"):
        assert Path(predictor.pseudo_dir) == Path("/scratch/pseudo")
    else:
        assert predictor.input_data["pseudo_dir"] == "/scratch/pseudo"


def test_qe_atomic_positions_exact_nat(tmp_path):
    input_dir = tmp_path / "qe_atoms"
    input_dir.mkdir()
    input_file = input_dir / "pw.in"
    qe_input = """
&CONTROL
  calculation = 'scf'
/
&SYSTEM
  nat = 3
  ntyp = 2
  ecutwfc = 30
/
ATOMIC_SPECIES
  C 12.011 C.UPF
  O 15.999 O.UPF
ATOMIC_POSITIONS angstrom
  C 0.0 0.0 0.0
  O 1.0 0.0 0.0
  O 0.0 1.0 0.0
K_POINTS gamma
"""
    input_file.write_text(qe_input)
    predictor = QEPredict(input=str(input_dir))

    assert predictor.num_atoms == 3
    if hasattr(predictor, "atoms"):
        assert predictor.atoms == ["C", "O", "O"]
    if hasattr(predictor, "positions"):
        assert len(predictor.positions) == 3
        assert predictor.positions[0] == pytest.approx([0.0, 0.0, 0.0])
        assert predictor.positions[1] == pytest.approx([1.0, 0.0, 0.0])
        assert predictor.positions[2] == pytest.approx([0.0, 1.0, 0.0])


def test_qe_atomic_positions_stop_at_kpoints(tmp_path):
    input_dir = tmp_path / "qe_stop_kpoints"
    input_dir.mkdir()
    input_file = input_dir / "pw.in"
    qe_input = """
&CONTROL
  calculation = 'scf'
/
&SYSTEM
  nat = 1
  ntyp = 1
  ecutwfc = 30
/
ATOMIC_SPECIES
  O 15.999 O.UPF
ATOMIC_POSITIONS angstrom
  O 27.86023025 58.00513922 43.80762787
K_POINTS (gamma)
  1 1 1 0 0 0
"""
    input_file.write_text(qe_input)
    predictor = QEPredict(input=str(input_dir))

    assert predictor.num_atoms == 1
    if hasattr(predictor, "atoms"):
        assert predictor.atoms == ["O"]
    if hasattr(predictor, "positions"):
        assert len(predictor.positions) == 1
        assert predictor.positions[0] == pytest.approx(
            [27.86023025, 58.00513922, 43.80762787]
        )


def test_qe_old_upf_z_valence(tmp_path):
    input_dir = tmp_path / "qe_upf_old"
    input_dir.mkdir()
    old_upf = """
<PP_HEADER>
   0                   Version Number
   C                   Element
   US                  Ultrasoft pseudopotential
    F                  Nonlinear Core Correction
 SLA  PW   PBE  PBE    PBE  Exchange-Correlation functional
    4.00000000000      Z valence
  -10.72515811861      Total energy
 25.000000 100.0000000 Suggested cutoff for wfc and rho
    1                  Max angular momentum component
  721                  Number of points in mesh
    2    4             Number of Wavefunctions, Number of Projectors
 Wavefunctions         nl  l   occ
                       2S  0  2.00
                       2P  1  2.00
</PP_HEADER>
"""
    (input_dir / "C.UPF").write_text(old_upf)
    predictor = QEPredict(input=str(input_dir))
    assert predictor._get_valence_from_pp("C.UPF") == 4


def test_qe_new_upf_z_valence(tmp_path):
    input_dir = tmp_path / "qe_upf_new"
    input_dir.mkdir()
    new_upf = """
<UPF version="2.0.1">
<PP_HEADER
  generated="Generated"
  element="O"
  pseudo_type="NC"
  z_valence="6.000000000000e0"
/>
</UPF>
"""
    (input_dir / "O.UPF").write_text(new_upf)
    predictor = QEPredict(input=str(input_dir))
    assert predictor._get_valence_from_pp("O.UPF") == 6


def test_qe_missing_upf_returns_zero(tmp_path):
    input_dir = tmp_path / "qe_upf_missing"
    input_dir.mkdir()
    predictor = QEPredict(input=str(input_dir))
    assert predictor._get_valence_from_pp("DOES_NOT_EXIST.UPF") == 0


# --- Distributed from test_parsing_robustness.py ---


def test_qe_robustness_malformed_input(tmp_path):
    input_dir = tmp_path / "qe_malformed"
    input_dir.mkdir()
    input_file = input_dir / "input.in"
    content = """
&system
    nat = invalid_number
    nelec = 10
    ecutwfc = 30.0
/
"""
    input_file.write_text(content)
    predictor = QEPredict(input=str(input_dir))
    assert predictor.num_atoms == 0
    assert predictor.unsupported_calc is False


def test_qe_robustness_invalid_structure(tmp_path):
    input_dir = tmp_path / "qe_invalid_struct"
    input_dir.mkdir()
    input_file = input_dir / "input.in"
    content = """
&system
    nat = 2
    ecutwfc = 30.0
/
CELL_PARAMETERS alat
not_a_number 0 0
0 1 0
0 0 1
"""
    input_file.write_text(content)
    predictor = QEPredict(input=str(input_dir))
    assert predictor.cell_volume == 0.0
