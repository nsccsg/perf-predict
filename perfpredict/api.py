from perfpredict.apps.vasp import VASPPredict
from perfpredict.apps.qe import QEPredict
from perfpredict.apps.gromacs import GromacsPredict
from perfpredict.utils.machine import MachineInfo
from perfpredict.utils.heuristics import apply_performance_profile
from typing import Literal


def PerfPredict(
    app: Literal["vasp", "qe", "gromacs"],
    input_file: str,
    machine: str,
    mode: Literal["quick", "model"] = "quick",
    debug: bool = False,
    profile: Literal["balanced", "speed", "economy"] = "balanced",
) -> tuple[int, float, int]:
    """
    Predict computational resources required for an HPC application.

    Args:
        app:
            Application to predict resources for.
            Options: "vasp", "qe", "gromacs".

        input_file:
            Path to the application input file or input directory.
            Default: "./"

        machine:
            Target HPC system.
            Available options can be obtained from
            MachineInfo.MACHINE_PROFILES.

        mode:
            Prediction mode. Default: "quick".
            Options:
            - quick: Heuristics-based recommendations
            - model: Regression model-based recommendations

        debug:
            Enable debugging output. Default: False.

        profile:
            Resource allocation strategy. Default: "balanced".
            Options:
            - economy: 0.5x of recommended resources
            - balanced: 1.0x of recommended resources
            - speed: 2x of recommended resources

    Returns:
        tuple[int, float, int]:
            A tuple containing:
            - gpu_cards: Recommended number of GPUs.
            - cpu_nodes: Recommended number of CPU nodes.
            - cpu_cores: Recommended number of CPU cores.

    Raises:
        ValueError:
            If the application, machine, or profile is unsupported.

    Example:
        >>> gpu, nodes, cores = PerfPredict(
        ...     app="vasp",
        ...     input_file="./example/qe/1_grir443/",
        ...     machine="asp2a",
        ...     mode="quick",
        ...     profile="balanced"
        ... )
    """

    MachineInfo.set_override(machine)

    predictor_map = {
        "vasp": VASPPredict,
        "qe": QEPredict,
        "gromacs": GromacsPredict,
    }

    predictor_cls = predictor_map.get(app)

    if predictor_cls is None:
        raise ValueError(
            f"Unsupported application: {app}. Available options: {list(predictor_map)}"
        )

    pred = predictor_cls(input=input_file)
    result = pred.predict(mode, debug)

    gpu_cards, cpu_nodes, cpu_cores = result[:3]

    return apply_performance_profile(gpu_cards, cpu_nodes, cpu_cores, profile)
