import pytest
from perfpredict.apps.vasp import VASPPredict


@pytest.fixture
def vasp_input_dir(tmp_path):
    input_dir = tmp_path / "vasp_input"
    input_dir.mkdir()

    # Create basic VASP files
    incar = input_dir / "INCAR"
    incar.write_text("ENCUT = 400\nISPIN = 2\nLHFCALC = .TRUE.\n")

    kpoints = input_dir / "KPOINTS"
    kpoints.write_text("Automatic mesh\n0\nMonkhorst-Pack\n2 2 2\n0 0 0")

    poscar = input_dir / "POSCAR"
    poscar.write_text("""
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

    potcar = input_dir / "POTCAR"
    potcar.write_text("ZVAL = 4.0\nENMAX = 300.0\n")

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

    incar = input_dir / "INCAR"
    incar.write_text("ALGO = GW\n")

    kpoints = input_dir / "KPOINTS"
    kpoints.write_text("L\n1\n0 0 0\n0 0 0")

    poscar = input_dir / "POSCAR"
    poscar.write_text("1.0\n1 0 0\n0 1 0\n0 0 1\n1\nSi\nDirect\n0 0 0")

    potcar = input_dir / "POTCAR"
    potcar.write_text("ZVAL = 4.0\nENMAX = 300.0\n")

    predictor = VASPPredict(input=str(input_dir))
    assert predictor.unsupported_calc is True
