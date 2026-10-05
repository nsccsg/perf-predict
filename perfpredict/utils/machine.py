import socket
from typing import Any


class MachineInfo:
    """
    A class to hold machine-specific information.
    """

    MACHINE_PROFILES: dict[str, dict[str, Any]] = {
        "asp2a": {
            "cards_per_node": 4,
            "cores_per_node": 128,
            "memory_per_node": 440,  # GB
            "net": "100 Gb/sec (4X EDR)",  # ibstatus
            "cpu": "AMD EPYC 7713 64-Core Processor",  # lscpu
            "gpu": "NVIDIA A100-SXM4-40GB",  # nvidia-smi --query-gpu name --format=csv
            "scheduler": "pbs",
            "default_queue": "normal",
            "mpi_launcher": "mpirun",
            "gpu_omp_threads": 16,  # OpenMP threads per GPU rank in GPU jobs
            "memory_per_core": 4,  # GB/core assumed for partial-node CPU requests
            "pbs_requires_mem": True,  # mem= must be given in PBS select chunks
        },
        "asp2b": {
            "cards_per_node": 8,
            "cores_per_node": 192,
            "memory_per_node": 690,
            "net": "SA420M 400GbE",  # cxi_stat
            "cpu": "AMD EPYC 9655 96-Core Processor",  # lscpu | grep 'Model name'
            "gpu": "NVIDIA H200",  # nvidia-smi --query-gpu=name --format=csv
            "scheduler": "pbs",
            "default_queue": "normal",
            "mpi_launcher": "mpirun",
            "gpu_omp_threads": 24,
            "memory_per_core": 3.5,
            "pbs_requires_mem": False,  # scheduler assigns memory automatically
        },
    }

    # Hostname substring -> machine profile key. When onboarding a new
    # cluster, add a pattern here AND an entry to MACHINE_PROFILES;
    # detection only activates once a profile exists for the match.
    HOSTNAME_PATTERNS: dict[str, str] = {
        "asp2a": "asp2a",
        "asp2b": "asp2b",
    }

    DEFAULT_MACHINE = "asp2a"

    # Set by the CLI (--machine) via set_override(); applies process-wide
    # so MachineInfo() constructions deeper in the call stack honour it.
    _process_override: str | None = None

    @classmethod
    def set_override(cls, machine: str) -> None:
        """
        Pin the machine profile for this process. Raises on unknown names.
        """
        machine = machine.lower()
        if machine not in cls.MACHINE_PROFILES:
            raise ValueError(
                f"Unknown machine '{machine}'. "
                f"Available profiles: {sorted(cls.MACHINE_PROFILES)}"
            )
        cls._process_override = machine

    def __init__(self, machine: str | None = None):
        self.machine = self._resolve_machine(machine)

    @classmethod
    def _resolve_machine(cls, machine: str | None = None) -> str:
        """
        Resolves the active machine profile.

        Precedence:
          1. Explicit ``machine`` argument or process override
             (unknown names raise, so typos fail loud).
          2. Hostname pattern detection (see HOSTNAME_PATTERNS).
          3. DEFAULT_MACHINE, with a warning.
        """
        override = machine or cls._process_override
        if override:
            override = override.lower()
            if override not in cls.MACHINE_PROFILES:
                raise ValueError(
                    f"Unknown machine '{override}'. "
                    f"Available profiles: {sorted(cls.MACHINE_PROFILES)}"
                )
            return override

        hostname = socket.gethostname().lower()
        for pattern, name in cls.HOSTNAME_PATTERNS.items():
            if pattern in hostname and name in cls.MACHINE_PROFILES:
                return name

        print(
            f"WARNING: Could not detect machine from hostname '{hostname}'; "
            f"falling back to '{cls.DEFAULT_MACHINE}'. "
            "Pass --machine to override."
        )
        return cls.DEFAULT_MACHINE

    def get_machine(self) -> str:
        """
        Returns the resolved machine name.
        """
        return self.machine

    def get_resources(self):
        """
        Returns resource specifications based on the machine.

        Returns:
            dict: A dictionary containing resource specifications.
        """
        profile = self.MACHINE_PROFILES.get(self.machine, None)
        if profile is not None and profile.get("cores_per_node") is None:
            raise NotImplementedError(
                f"Machine profile '{self.machine}' is a scaffold with "
                "placeholder values; fill in MACHINE_PROFILES before use."
            )
        return profile
