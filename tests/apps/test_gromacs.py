from perfpredict.apps.gromacs import GromacsPredict


def test_gromacs_parse_gro_success(tmp_path):
    # Create a dummy .gro file
    # Line 1: Title
    # Line 2: Num atoms
    # ... Atoms ...
    # Last line: Box dimensions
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


def test_gromacs_resource_prediction_small(tmp_path):
    gro_content = "Small System\n5000\n" + "\n" * 5000 + "5.0 5.0 5.0\n"
    gro_file = tmp_path / "test.gro"
    gro_file.write_text(gro_content)

    predictor = GromacsPredict(input=str(tmp_path))
    gpu, nodes, cores = predictor.predict_resources()

    assert gpu == 1
    assert nodes is None
    assert cores == 8  # nearest_power_of_2(5000 // 5000) = 1, but max(8, 1) = 8


def test_gromacs_resource_prediction_large(tmp_path):
    gro_content = "Large System\n300000\n" + "\n" * 300000 + "20.0 20.0 20.0\n"
    gro_file = tmp_path / "test.gro"
    gro_file.write_text(gro_content)

    predictor = GromacsPredict(input=str(tmp_path))
    gpu, nodes, cores = predictor.predict_resources()

    # 300k atoms:
    # CPU: ceil(300k / 250k) = 2 nodes
    # GPU: ceil(300k / 100k) = 3 GPUs
    assert nodes == 2
    assert gpu == 3
    assert cores is None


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

    # Test CPU command (nodes)
    # Assuming MachineInfo returns something, but we can test if it formats correctly
    # We don't strictly need to mock MachineInfo if we just want to check the string
    # but let's be careful.
    pass
