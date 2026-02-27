from perfpredict.utils import maths
import pytest


def test_cpo2():
    for tc in [
        (1, 1),
        (2, 2),
        (3, 2),
        (4, 4),
        (5, 4),
        (7, 4),
        (8, 8),
        (30, 16),
        (31, 16),
        (32, 32),
        (1023, 512),
        (1024, 1024),
        (1025, 1024),
        (9223372036854775807, 4611686018427387904),
    ]:
        gave = maths.nearest_power_of_2(tc[0])
        assert gave == tc[1], f"npo2({tc[0]}) = {tc[1]}; gave {gave} instead"


@pytest.mark.benchmark(group="nearest_power_of_2")
def test_benchmark_powers(benchmark):
    result = benchmark(maths.nearest_power_of_2, 10**15)
    assert result <= 10**15


def test_rof():
    for tc in [
        (1, 1),
        (2, 2),
        (3, 1),
        (4, 4),
        (5, 1),
        (6, 2),
        (12, 4),
        (30, 2),
        (32, 32),
        (1024, 1024),
        (1025, 1),
        (2**60, 2**60),
        (2**60 * 7, 2**60),
    ]:
        gave = maths.remove_odd_factors(tc[0])
        assert gave == tc[1], f"rof({tc[0]}) = {tc[1]}; gave {gave} instead"


@pytest.mark.benchmark(group="remove_odd_factors")
def test_benchmark_benchmark(benchmark):
    benchmark(maths.remove_odd_factors, 2**60)


def test_genfac_new():
    for tc in [
        # (n, fac, expected)
        (10, 5, 5),
        (30, 2, 2),
        (46, 3, 1),
        (56, 2, 8),
        (81, 3, 81),
        (1, 7, 1),
        (0, 5, 0),
        (1024, 2, 1024),
        (135, 3, 27),
        (2**100, 2, 2**100),
        (3**10, 3, 3**10),
        (3**10 * 7, 3, 3**10),
    ]:
        gave = maths.remove_general_factors(tc[0], tc[1])
        assert gave == tc[2], f"genfac({tc[0]}, {tc[1]}) = {tc[2]}; gave {gave} instead"


@pytest.mark.benchmark(group="remove_general_factors")
def test_benchmark_gen_fac(benchmark):
    benchmark(maths.remove_general_factors, 2**60, 5)
