from perfpredict.model.data_ingestion import (
    parse_qe_output,
    parse_qe_directory,
    parse_outcar,
)


def test_parse_qe_output_cpu(tmp_path):
    output_file = tmp_path / "output.out"
    content = """
     Parallel version (MPI & OpenMP), running on    16 processor cores
     Number of MPI processes:               4
     Threads/MPI process:                     4
     
     GPU acceleration is INACTIVE.
     
     electrons    :    100.00s CPU    110.00s WALL (       2 calls)
     
     PWSCF        :   5m23.28s CPU   6m 4.58s WALL
"""
    output_file.write_text(content)

    procs, loop_time, is_gpu = parse_qe_output(str(output_file))
    assert procs == "16"
    assert loop_time == 55.0
    assert is_gpu == 0


def test_parse_qe_output_gpu(tmp_path):
    output_file = tmp_path / "output.out"
    content = """
     Parallel version (MPI & OpenMP), running on    1536 processor cores
     Number of MPI processes:               384
     Threads/MPI process:                     4
     
     GPU acceleration is ACTIVE.
     
     electrons    :    1000.00s CPU    1200.00s WALL (       5 calls)
     
     PWSCF        :   20m23.28s CPU   25m 4.58s WALL
"""
    output_file.write_text(content)

    procs, loop_time, is_gpu = parse_qe_output(str(output_file))
    assert procs == "1536"
    assert loop_time == 240.0
    assert is_gpu == 1


def test_parse_qe_directory(tmp_path):
    calc_dir = tmp_path / "calc1"
    calc_dir.mkdir()

    # Create input
    input_file = calc_dir / "input.in"
    content_in = """
&system
    nat = 2
    ecutwfc = 30.0
/
ATOMIC_POSITIONS alat
Si 0.0 0.0 0.0
Si 0.25 0.25 0.25
CELL_PARAMETERS alat
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
"""
    input_file.write_text(content_in)

    # Create output
    output_file = calc_dir / "output.out"
    content_out = """
     Parallel version (MPI & OpenMP), running on    16 processor cores
     electrons    :    100.00s CPU    110.00s WALL (       2 calls)
"""
    output_file.write_text(content_out)

    feats = parse_qe_directory(str(calc_dir))
    assert feats is not None
    assert feats["N_at"] == 2
    assert feats["nproc"] == "16"
    assert feats["loop_time"] == 55.0


def test_parse_outcar_cpu(tmp_path):
    outcar_file = tmp_path / "OUTCAR"
    content = """
    running 32 mpi-ranks, with 1 threads/rank, on 4 nodes
    
    Iteration      1( 10 )
    LOOP: real time 10.0
    
    FORLOC real time 1.0
    
    LOOP+ real time 20.0
"""
    outcar_file.write_text(content)

    procs, threads, nodes, avg_loop, is_gpu, force_stress_time = parse_outcar(
        str(outcar_file)
    )
    assert procs == "32"
    assert threads == "1"
    assert nodes == "4"
    assert avg_loop == 10.0 / 10  # loop_time 10.0 / temp_e_steps 10
    assert is_gpu == 0
    assert force_stress_time == 1.0


def test_parse_outcar_gpu(tmp_path):
    outcar_file = tmp_path / "OUTCAR"
    content = """
    running 64 mpi-ranks, with 1 threads/rank, on 8 nodes
    OpenACC
    
    Iteration      1( 5 )
    LOOP: real time 5.0
    
    LOOP+ real time 15.0
"""
    outcar_file.write_text(content)

    procs, threads, nodes, avg_loop, is_gpu, force_stress_time = parse_outcar(
        str(outcar_file)
    )
    assert procs == "64"
    assert is_gpu == 1
    assert avg_loop == 5.0 / 5


def test_parse_outcar_without_loop_plus_is_not_available(tmp_path):
    """Without a LOOP+ block the run never completed its first ionic step;
    the accumulated LOOP: times alone are not a usable estimate, so timing
    must come back as not available (and the pipeline files the job as
    failed) instead of a partial-run average."""
    outcar_file = tmp_path / "OUTCAR"
    outcar_file.write_text(
        "    running 32 mpi-ranks, with 1 threads/rank, on 4 nodes\n"
        "    Iteration      1(  8 )\n"
        "    LOOP: real time 10.0\n"
        "    LOOP: real time 12.0\n"
        "    Broyden mixing: rho\n"
    )

    assert parse_outcar(str(outcar_file)) == (None,) * 6


def test_parse_outcar_loop_without_header_no_crash(tmp_path):
    """LOOP+ before any 'Iteration 1(' line means no electronic steps were
    seen; the average must not divide by zero - it reports not-available."""
    outcar_file = tmp_path / "OUTCAR"
    outcar_file.write_text("LOOP+ real time 20.0\n")

    assert parse_outcar(str(outcar_file)) == (None,) * 6
