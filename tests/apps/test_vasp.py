import pytest
from perfpredict.apps.vasp import VASPPredict


@pytest.fixture
def vasp_input_dir(tmp_path):
    input_dir = tmp_path / "vasp_input"
    input_dir.mkdir()

    # Create basic VASP files
    (input_dir / "INCAR").write_text("ENCUT = 400\nISPIN = 2\nLHFCALC = .TRUE.\n")
    (input_dir / "KPOINTS").write_text(
        "Automatic mesh\n0\nMonkhorst-Pack\n2 2 2\n0 0 0"
    )
    (input_dir / "POSCAR").write_text("""
1.0
10.0 0.0 0.0
0.0 10.0 0.0
0.0 0.0 10.0
Si
2
Direct
0.0 0.0 0.0
0.25 0.25 0.25
""")
    (input_dir / "POTCAR").write_text("ZVAL = 4.0\nENMAX = 300.0\n")

    return str(input_dir)


def test_vasp_predict_basic(vasp_input_dir):
    predictor = VASPPredict(input=vasp_input_dir)

    assert predictor.num_atoms == 2
    assert predictor.is_spin_polarized is True
    assert predictor.is_hybrid is True
    assert predictor.cell_volume == 1000.0
    assert predictor.num_kpoints == 2
    assert predictor.num_g_vectors > 0


def test_vasp_predict_unsupported(tmp_path):
    input_dir = tmp_path / "vasp_unsupported"
    input_dir.mkdir()

    (input_dir / "INCAR").write_text("ALGO = GW\n")
    (input_dir / "KPOINTS").write_text("L\n1\n0 0 0\n0 0 0")
    (input_dir / "POSCAR").write_text("1.0\n1 0 0\n0 1 0\n0 0 1\n1\nSi\nDirect\n0 0 0")
    (input_dir / "POTCAR").write_text("ZVAL = 4.0\nENMAX = 300.0\n")

    predictor = VASPPredict(input=str(input_dir))
    assert predictor.unsupported_calc is True


# --- Distributed from test_parsing_robustness.py ---


def test_vasp_robustness_malformed_incar(tmp_path):
    input_dir = tmp_path / "vasp_malformed"
    input_dir.mkdir()

    # Create a malformed INCAR with a non-numeric KPAR
    (input_dir / "INCAR").write_text("KPAR = not_a_number\nENCUT = 400")

    # Create dummy POSCAR and POTCAR to avoid FileNotFoundError
    (input_dir / "POSCAR").write_text(
        "VASP 5\n1.0\n0.0 0.0 0.0\n0.0 0.0 0.0\n0.0 0.0 0.0\n1\nSi\n0.0 0.0 0.0\nDirect\n0.0 0.0 0.0\n"
    )
    (input_dir / "POTCAR").write_text("ZVAL = 4.0\nENMAX = 300.0")
    (input_dir / "KPOINTS").write_text("K-Points\n1\nMonkhorst-Pack\n0 0 0")

    predictor = VASPPredict(input=str(input_dir))
    # kpar should fallback to default 1 and not crash
    assert predictor.kpar == 1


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
