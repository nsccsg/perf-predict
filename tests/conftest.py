# conftest.py
import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--run-benchmarks",
        action="store_true",
        default=False,
        help="run benchmark tests",
    )


def pytest_collection_modifyitems(config, items):
    run_bench = config.getoption("--run-benchmarks")

    for item in items:
        if "benchmark" in item.keywords:
            if not run_bench:
                item.add_marker(
                    pytest.mark.skip(reason="need --run-benchmarks option to run")
                )
        else:
            if run_bench:
                item.add_marker(pytest.mark.skip(reason="skipping non-benchmark tests"))
