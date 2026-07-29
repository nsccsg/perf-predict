from pathlib import Path

import pytest


def make_bare_qe_parser(qe_class, tmp_path, input_text, pp_files=None):
    """
    Create a QE parser object without depending too much on the constructor.

    This assumes the parser implementation has:
      - self.input_file
      - self.input
      - self.input_data
      - _parse_input()

    If your QE class constructor is stable and lightweight, you can replace this
    with qe_class(input=str(input_file)).
    """
    input_file = tmp_path / "pw.in"
    input_file.write_text(input_text)

    if pp_files:
        for filename, content in pp_files.items():
            pp_path = tmp_path / filename
            pp_path.parent.mkdir(parents=True, exist_ok=True)
            pp_path.write_text(content)

    parser = qe_class.__new__(qe_class)
    parser.input = str(tmp_path)
    parser.input_file = str(input_file)
    parser.input_data = {}

    # Common attributes expected by _parse_input()
    parser.num_atoms = 0
    parser.num_electrons = 0
    parser.ecutwfc = 0.0
    parser.is_spin_polarized = False
    parser.has_soc = False
    parser.is_hybrid = False
    parser.unsupported_calc = False

    parser._parse_input()
    return parser


def test_qe_multiple_key_value_pairs_per_line(qe_class, tmp_path):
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

    parser = make_bare_qe_parser(qe_class, tmp_path, qe_input)

    assert parser.input_data["ibrav"] == "3"
    assert parser.input_data["celldm(1)"] == "132.28"
    assert parser.input_data["nat"] == "1532"
    assert parser.input_data["ntyp"] == "4"
    assert parser.input_data["ecutwfc"] == "25.0"
    assert parser.input_data["ecutrho"] == "100.0"
    assert parser.input_data["occupations"] == "smearing"
    assert parser.input_data["smearing"] == "gaussian"
    assert parser.input_data["degauss"] == "0.02"

    assert parser.num_atoms == 1532
    assert parser.ecutwfc == 25.0


def test_qe_fortran_d_notation(qe_class, tmp_path):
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

    parser = make_bare_qe_parser(qe_class, tmp_path, qe_input)

    assert parser.num_atoms == 96
    assert parser.ecutwfc == pytest.approx(45.0)
    assert parser._safe_float(parser.input_data["degauss"]) == pytest.approx(0.02)
    assert parser._safe_float(parser.input_data["ecutrho"]) == pytest.approx(360.0)


@pytest.mark.parametrize(
    ("pseudo_dir", "expected_suffix"),
    [
        ("'./'", ""),
        ("'./pseudo'", "pseudo"),
        ("'pseudo'", "pseudo"),
    ],
)
def test_qe_relative_pseudo_dir(qe_class, tmp_path, pseudo_dir, expected_suffix):
    qe_input = f"""
&CONTROL
  calculation = 'scf'
  pseudo_dir = {pseudo_dir}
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

    parser = make_bare_qe_parser(qe_class, tmp_path, qe_input)

    expected = Path(tmp_path)
    if expected_suffix:
        expected = expected / expected_suffix

    # Prefer testing parser.pseudo_dir if implemented.
    # Otherwise test input_data normalization.
    if hasattr(parser, "pseudo_dir"):
        assert Path(parser.pseudo_dir) == expected
    else:
        value = parser.input_data["pseudo_dir"]
        if value.startswith("./"):
            value = str(Path(tmp_path) / value[2:])
        elif not Path(value).is_absolute():
            value = str(Path(tmp_path) / value)
        assert Path(value) == expected


def test_qe_absolute_pseudo_dir(qe_class, tmp_path):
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

    parser = make_bare_qe_parser(qe_class, tmp_path, qe_input)

    if hasattr(parser, "pseudo_dir"):
        assert Path(parser.pseudo_dir) == Path("/scratch/pseudo")
    else:
        assert parser.input_data["pseudo_dir"] == "/scratch/pseudo"


def test_qe_atomic_positions_exact_nat(qe_class, tmp_path):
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

    parser = make_bare_qe_parser(qe_class, tmp_path, qe_input)

    assert parser.num_atoms == 3

    # These are the recommended attribute names.
    # Adjust if your parser stores them differently.
    if hasattr(parser, "atoms"):
        assert parser.atoms == ["C", "O", "O"]

    if hasattr(parser, "positions"):
        assert len(parser.positions) == 3
        assert parser.positions[0] == pytest.approx([0.0, 0.0, 0.0])
        assert parser.positions[1] == pytest.approx([1.0, 0.0, 0.0])
        assert parser.positions[2] == pytest.approx([0.0, 1.0, 0.0])


def test_qe_atomic_positions_stop_at_kpoints(qe_class, tmp_path):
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

    parser = make_bare_qe_parser(qe_class, tmp_path, qe_input)

    assert parser.num_atoms == 1

    if hasattr(parser, "atoms"):
        assert parser.atoms == ["O"]

    if hasattr(parser, "positions"):
        assert len(parser.positions) == 1
        assert parser.positions[0] == pytest.approx(
            [27.86023025, 58.00513922, 43.80762787]
        )


def test_qe_old_upf_z_valence(qe_class, tmp_path):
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

    parser = qe_class.__new__(qe_class)
    parser.input = str(tmp_path)

    pp_file = tmp_path / "C.UPF"
    pp_file.write_text(old_upf)

    assert parser._get_valence_from_pp("C.UPF") == 4


def test_qe_new_upf_z_valence(qe_class, tmp_path):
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

    parser = qe_class.__new__(qe_class)
    parser.input = str(tmp_path)

    pp_file = tmp_path / "O.UPF"
    pp_file.write_text(new_upf)

    assert parser._get_valence_from_pp("O.UPF") == 6


def test_qe_missing_upf_returns_zero(qe_class, tmp_path):
    parser = qe_class.__new__(qe_class)
    parser.input = str(tmp_path)

    assert parser._get_valence_from_pp("DOES_NOT_EXIST.UPF") == 0
