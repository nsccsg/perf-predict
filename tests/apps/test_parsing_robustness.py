from perfpredict.apps.vasp import VASPPredict
from perfpredict.apps.qe import QEPredict
from perfpredict.apps.gromacs import GromacsPredict


def test_vasp_robustness_malformed_incar(tmp_path):
    input_dir = tmp_path / "vasp_malformed"
    input_dir.mkdir()

    # Create a malformed INCAR with a non-numeric KPAR
    incar = input_dir / "INCAR"
    incar.write_text("KPAR = not_a_number\nENCUT = 400")

    # Create dummy POSCAR and POTCAR to avoid FileNotFoundError
    (input_dir / "POSCAR").write_text(
        "VASP 5\n1.0\n0.0 0.0 0.0\n0.0 0.0 0.0\n0.0 0.0 0.0\n1\nSi\n0.0 0.0 0.0\nDirect\n0.0 0.0 0.0\n"
    )
    (input_dir / "POTCAR").write_text("ZVAL = 4.0\nENMAX = 300.0")
    (input_dir / "KPOINTS").write_text("K-Points\n1\nMonkhorst-Pack\n0 0 0")

    predictor = VASPPredict(input=str(input_dir))
    # kpar should fallback to default 1 and not crash
    assert predictor.kpar == 1
    # Since it's a simple dummy POSCAR, it might be marked as unsupported if
    # our coordinates parsing is too strict.
    # For this test, we primarily care that it didn't crash.


def test_vasp_robustness_invalid_poscar(tmp_path):
    input_dir = tmp_path / "vasp_invalid_poscar"
    input_dir.mkdir()

    (input_dir / "INCAR").write_text("ENCUT = 400")
    # Malformed POSCAR: scaling factor is not a number
    (input_dir / "POSCAR").write_text(
        "VASP 5\nnot_a_number\n0 0 0\n0 0 0\n0 0 0\n1\nSi\n1 0 0 0\nDirect\n0 0 0"
    )
    (input_dir / "POTCAR").write_text("ZVAL = 4.0\nENMAX = 300.0")
    (input_dir / "KPOINTS").write_text("K-Points\n1\nMonkhorst-Pack\n0 0 0")

    predictor = VASPPredict(input=str(input_dir))
    assert predictor.unsupported_calc is True


def test_qe_robustness_malformed_input(tmp_path):
    input_dir = tmp_path / "qe_malformed"
    input_dir.mkdir()

    # Create a malformed input file with non-numeric nat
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
    # num_atoms should fallback to 0 and not crash
    assert predictor.num_atoms == 0
    assert (
        predictor.unsupported_calc is False
    )  # In QE, safe_int just returns default, doesn't mark unsupported unless Exception is raised in _parse_files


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
    # This shouldn't crash, but if no valid lattice was found, volume remains 0.0
    assert predictor.cell_volume == 0.0


def test_gromacs_robustness_malformed_gro(tmp_path):
    input_dir = tmp_path / "gmx_malformed"
    input_dir.mkdir()

    gro_file = input_dir / "test.gro"
    # Malformed .gro: second line (atom count) is not a number
    content = "Title\nnot_a_number\n\n10.0 10.0 10.0\n"
    gro_file.write_text(content)

    predictor = GromacsPredict(input=str(input_dir))
    assert predictor.num_atoms == 0
    assert predictor.unsupported_calc is True
