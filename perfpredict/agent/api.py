from __future__ import annotations

import contextlib
import io
from pathlib import Path
from typing import Any

from perfpredict.agent.schema import ResourceRecommendation
from perfpredict.apps.qe import QEPredict
from perfpredict.apps.vasp import VASPPredict


class Args:
    """Small compatibility object for existing predict(args) methods."""

    def __init__(self, mode: str):
        self.mode = mode


def _build_predictor(app: str, input_path: str):
    app_normalized = app.lower()

    if app_normalized in {"vasp"}:
        return VASPPredict(input_path)

    if app_normalized in {"qe", "quantum_espresso", "quantum-espresso"}:
        return QEPredict(input_path)

    raise ValueError(f"Unsupported app {app!r}. Supported values are: vasp, qe.")


def _safe_get_metadata(predictor) -> dict[str, Any]:
    fields = [
        "num_atoms",
        "num_electrons",
        "num_kpoints",
        "ecutwfc",
        "is_hybrid",
        "is_spin_polarized",
        "has_soc",
        "box_volume",
    ]

    metadata = {}

    for field in fields:
        if hasattr(predictor, field):
            metadata[field] = getattr(predictor, field)

    if hasattr(predictor, "get_feats"):
        with contextlib.suppress(Exception):
            metadata["features"] = predictor.get_feats()

    return metadata


def predict_resources(
    app: str,
    input_path: str,
    mode: str = "quick",
    machine: str = "asp2a",
) -> ResourceRecommendation:
    """
    Programmatic entry point for PerfPredict.

    Returns structured data suitable for agent/tool usage.
    """
    path = Path(input_path).expanduser().resolve()

    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")

    predictor = _build_predictor(app, str(path))

    stdout_buffer = io.StringIO()
    warnings: list[str] = []

    with contextlib.redirect_stdout(stdout_buffer):
        result = predictor.predict(Args(mode=mode))

    # Apps may return (gpu, nodes, cores) or (gpu, nodes, cores, walltime)
    gpu_cards, cpu_nodes, cpu_cores = result[:3]
    walltime_hours = result[3] if len(result) > 3 else None

    if walltime_hours is None and hasattr(predictor, "estimate_walltime"):
        with contextlib.suppress(Exception):
            walltime_hours = predictor.estimate_walltime()

    captured = stdout_buffer.getvalue()

    for line in captured.splitlines():
        if "WARNING" in line.upper():
            warnings.append(line.strip())

    cmd_cpu, cmd_gpu = predictor.get_cmd(
        gpu_cards=gpu_cards,
        cpu_nodes=cpu_nodes,
        cpu_cores=cpu_cores,
    )

    return ResourceRecommendation(
        app=app.lower(),
        input_path=str(path),
        mode=mode,
        machine=machine,
        gpu_cards=gpu_cards,
        cpu_nodes=cpu_nodes,
        cpu_cores=cpu_cores,
        command_cpu=cmd_cpu,
        command_gpu=cmd_gpu,
        metadata=_safe_get_metadata(predictor),
        warnings=warnings,
        walltime_hours=walltime_hours,
    )
