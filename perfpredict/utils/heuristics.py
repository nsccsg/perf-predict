from dataclasses import dataclass
from typing import Dict, Optional, Tuple
from perfpredict.utils.maths import nearest_power_of_2
from perfpredict.utils.machine import MachineInfo


@dataclass
class HeuristicsProfile:
    cpu_min_atoms: int
    cpu_reg_threshold: float
    cpu_hybrid_threshold: float

    gpu_min_atoms: int
    gpu_reg_threshold: float
    gpu_hybrid_threshold: float

    cpu_small_reg_mult: int
    cpu_small_hybrid_mult: int

    soc_scale: int
    gpu_type: str


class HeuristicsManager:
    """Manages and applies resource heuristics across different HPC sites."""

    SITES_PROFILES = {
        "asp2a": HeuristicsProfile(
            cpu_min_atoms=50,
            cpu_reg_threshold=100.0,
            cpu_hybrid_threshold=25.0,
            gpu_min_atoms=50,
            gpu_reg_threshold=100.0,
            gpu_hybrid_threshold=25.0,
            cpu_small_reg_mult=1,
            cpu_small_hybrid_mult=4,
            soc_scale=2,
            gpu_type="A100",
        ),
        # TODO: tune for ASPIRE 2B. Assume same as ASPIRE 2A for now.
        "asp2b": HeuristicsProfile(
            cpu_min_atoms=50,
            cpu_reg_threshold=100.0,
            cpu_hybrid_threshold=25.0,
            gpu_min_atoms=50,
            gpu_reg_threshold=100.0,
            gpu_hybrid_threshold=25.0,
            cpu_small_reg_mult=1,
            cpu_small_hybrid_mult=4,
            soc_scale=2,
            gpu_type="H200",
        ),
    }

    def __init__(self, site_id: Optional[str] = None):
        if site_id is None:
            site_id = MachineInfo().machine

        self.site_id = site_id
        if site_id not in self.SITES_PROFILES:
            raise ValueError(f"No heuristics profile configured for site '{site_id}'")

        self.profile = self.SITES_PROFILES[site_id]
        if self.profile.cpu_reg_threshold <= 0:
            raise NotImplementedError(
                f"Heuristics profile for site '{site_id}' is a scaffold "
                "with placeholder thresholds; fill in SITES_PROFILES "
                "before use."
            )

    def predict_resources(
        self, num_atoms: int, num_kpoints: int, is_hybrid: bool, has_soc: bool
    ) -> Tuple[Optional[float], Optional[float], Optional[float], Dict[str, str]]:
        """
        Calculates recommended CPU and GPU resources based on the active site profile.

        Returns:
            Tuple containing (gpu_cards, cpu_nodes, cpu_cores, descriptions)
        """
        gpu_cards, cpu_nodes, cpu_cores = None, None, None
        descriptions = {}

        # Scaling factor for SOC
        scale = self.profile.soc_scale if has_soc else 1

        # --- CPU Recommendation ---
        if is_hybrid:
            if num_atoms >= self.profile.cpu_hybrid_threshold:
                cpu_nodes = (
                    round(num_atoms / self.profile.cpu_hybrid_threshold)
                    * num_kpoints
                    * scale
                )
                descriptions["cpu"] = (
                    f"Heuristic: 1 node per {self.profile.cpu_hybrid_threshold:.0f} atoms, per k-point for hybrid DFT"
                )
            else:
                cpu_cores = (
                    nearest_power_of_2(num_atoms)
                    * self.profile.cpu_small_hybrid_mult
                    * scale
                )
                descriptions["cpu"] = "Heuristic: small system scaling for hybrid DFT"
        else:
            if num_atoms >= self.profile.cpu_min_atoms:
                cpu_nodes = (
                    round(num_atoms / self.profile.cpu_reg_threshold)
                    * num_kpoints
                    * scale
                )
                descriptions["cpu"] = (
                    f"Heuristic: 1 node per {self.profile.cpu_reg_threshold:.0f} atoms, per k-point for regular DFT"
                )
            else:
                cpu_cores = (
                    nearest_power_of_2(num_atoms)
                    * self.profile.cpu_small_reg_mult
                    * scale
                )
                descriptions["cpu"] = "Heuristic: small system scaling for regular DFT"

        # --- GPU Recommendation ---
        if is_hybrid:
            if num_atoms < self.profile.gpu_hybrid_threshold:
                descriptions["gpu_warn"] = (
                    f"Your system has less than {self.profile.gpu_hybrid_threshold} atoms. "
                    "It may not utilise GPUs efficiently."
                )
            else:
                gpu_cards = max(
                    1,
                    round(num_atoms / self.profile.gpu_hybrid_threshold)
                    * num_kpoints
                    * scale,
                )

                descriptions["gpu"] = (
                    f"Heuristic: 1 {self.profile.gpu_type} card per "
                    f"{self.profile.gpu_hybrid_threshold:.0f} atoms, "
                    "per k-point for hybrid DFT"
                )
        else:
            if num_atoms < self.profile.gpu_min_atoms:
                descriptions["gpu_warn"] = (
                    f"Your system has less than {self.profile.gpu_min_atoms} atoms. "
                    "It may not utilise GPUs efficiently."
                )
            else:
                gpu_cards = max(
                    1,
                    round(num_atoms / self.profile.gpu_reg_threshold)
                    * num_kpoints
                    * scale,
                )

                descriptions["gpu"] = (
                    f"Heuristic: 1 {self.profile.gpu_type} card per "
                    f"{self.profile.gpu_reg_threshold:.0f} atoms, "
                    "per k-point for regular DFT"
                )

        return gpu_cards, cpu_nodes, cpu_cores, descriptions


def apply_performance_profile(gpu_cards, cpu_nodes, cpu_cores, profile):
    """
    Adjusts the predicted resources based on the selected performance profile.

    Args:
        gpu_cards: Predicted number of GPU cards.
        cpu_nodes: Predicted number of CPU nodes.
        cpu_cores: Predicted number of CPU cores.
        profile (str): Performance profile ('economy', 'balanced', 'speed').

    Returns:
        Tuple: Adjusted (gpu_cards, cpu_nodes, cpu_cores).
    """
    if profile == "economy":
        multiplier = 0.5
    elif profile == "balanced":
        multiplier = 1.0
    elif profile == "speed":
        multiplier = 2.0
    else:
        raise ValueError(
            f"Invalid performance profile '{profile}'. "
            "Valid options are: 'economy', 'balanced', 'speed'."
        )

    # Apply multiplier to resources
    if gpu_cards is not None:
        gpu_cards = max(1, int(gpu_cards * multiplier))
    if cpu_nodes is not None:
        cpu_nodes = cpu_nodes * multiplier
    if cpu_cores is not None:
        cpu_cores = max(4, int(cpu_cores * multiplier))  # minimum 4 cores

    return gpu_cards, cpu_nodes, cpu_cores
