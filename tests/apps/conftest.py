import importlib

import pytest


def resolve_class(module_name, candidate_names):
    """
    Resolve a class from a module using several possible class names.

    This makes the tests slightly more robust if the project uses names like:
    QEPredict, QuantumEspressoPredict, VaspPredict, VASPPredict, etc.
    """
    module = importlib.import_module(module_name)

    for name in candidate_names:
        if hasattr(module, name):
            return getattr(module, name)

    raise ImportError(
        f"Could not find any of {candidate_names} in module {module_name}"
    )


@pytest.fixture
def qe_class():
    return resolve_class(
        "perfpredict.apps.qe",
        [
            "QEPredict",
            "QuantumEspressoPredict",
            "QuantumEspressoPredictor",
        ],
    )


@pytest.fixture
def vasp_class():
    return resolve_class(
        "perfpredict.apps.vasp",
        [
            "VaspPredict",
            "VASPPredict",
            "VaspPredictor",
        ],
    )


@pytest.fixture
def gromacs_class():
    return resolve_class(
        "perfpredict.apps.gromacs",
        [
            "GromacsPredict",
            "GROMACSPredict",
            "GromacsPredictor",
        ],
    )
