from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class ResourceRecommendation:
    app: str
    input_path: str
    mode: str
    machine: str
    gpu_cards: int | None
    cpu_nodes: int | None
    cpu_cores: int | None
    command_cpu: str | None
    command_gpu: str | None
    metadata: dict[str, Any]
    warnings: list[str]
    walltime_hours: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
