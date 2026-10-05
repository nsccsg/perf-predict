from pytest import mark
from perfpredict.apps.gromacs import GromacsPredict


def test_gromacs_parse_gro_success(tmp_path):
    # Create a dummy .gro file
    gro_content = "Test System\n100\n" + "\n" * 100 + "10.0 10.0 10.0\n"
    gro_file = tmp_path / "test.gro"
    gro_file.write_text(gro_content)

    predictor = GromacsPredict(input=str(tmp_path))
    assert predictor.num_atoms == 100
    assert predictor.box_volume == 1000.0
    assert predictor.unsupported_calc is False


def test_gromacs_parse_missing_files(tmp_path):
    predictor = GromacsPredict(input=str(tmp_path))
    assert predictor.num_atoms == 0
    assert predictor.unsupported_calc is True


@mark.parametrize(
    "atom_count, box_dims, expected_gpu, expected_nodes, expected_cores",
    [
        (5000, "5.0 5.0 5.0", 1, None, 8),
        (300000, "20.0 20.0 20.0", 3, 2, None),
    ],
)
def test_gromacs_resource_prediction(
    tmp_path, atom_count, box_dims, expected_gpu, expected_nodes, expected_cores
):
    gro_content = f"System\n{atom_count}\n" + "\n" * atom_count + f"{box_dims}\n"
    gro_file = tmp_path / "test.gro"
    gro_file.write_text(gro_content)

    predictor = GromacsPredict(input=str(tmp_path))
    gpu, nodes, cores = predictor.predict_resources()

    assert gpu == expected_gpu
    assert nodes == expected_nodes
    assert cores == expected_cores


def test_gromacs_gpu_label_uses_site_profile(tmp_path, capsys, monkeypatch):
    from perfpredict.utils.heuristics import HeuristicsManager
    from perfpredict.utils.machine import MachineInfo

    monkeypatch.setattr(MachineInfo, "_process_override", "asp2a")

    gro_content = "System\n300000\n" + "\n" * 300000 + "20.0 20.0 20.0\n"
    gro_file = tmp_path / "test.gro"
    gro_file.write_text(gro_content)

    predictor = GromacsPredict(input=str(tmp_path))
    predictor._predict_general()
    out = capsys.readouterr().out

    label = HeuristicsManager(site_id="asp2a").profile.gpu_type
    assert f"{label} card(s)" in out


def test_gromacs_cmd_generation():
    predictor = GromacsPredict()
    # Test GPU command
    cmd_cpu, cmd_gpu = predictor.get_cmd(gpu_cards=2)
    assert "gmx_mpi mdrun -nb gpu -pme gpu" in cmd_gpu
    assert "mpirun -np 2" in cmd_gpu

    # Test CPU command (cores)
    cmd_cpu, cmd_gpu = predictor.get_cmd(cpu_cores=16)
    assert "gmx mdrun -nt 16" in cmd_cpu
    assert cmd_gpu is None


# --- Distributed from test_parsing_robustness.py ---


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
