from perfpredict.apps.qe import QEPredict


def test_qe_predict_bands_kpoints(tmp_path):
    input_dir = tmp_path / "qe_bands"
    input_dir.mkdir()

    # Create input with band structure k-points (tpiba_b)
    input_file = input_dir / "input.in"
    content = """
&control
    calculation = 'bands'
/
&system
    nat = 2
    ecutwfc = 30.0
/
K_POINTS {tpiba_b}
3
0.0 0.0 0.0 10
0.5 0.0 0.0 20
0.0 0.0 0.5 0
"""
    input_file.write_text(content)

    # In our current implementation, QEPredict takes a file path
    predictor = QEPredict(input=str(input_file))

    # Total k-points should be sum of weights: 10 + 20 = 30
    assert predictor.num_kpoints == 30
