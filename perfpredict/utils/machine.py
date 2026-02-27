import socket

# Make a class to define the resources of different machines later.


class MachineInfo:
    """
    A class to hold machine-specific information.
    """

    def __init__(self):
        self.machine = self.get_machine()

    def get_machine(self) -> str:
        """
        Determines the machine name based on the hostname.

        Returns:
            str: The name of the machine.
        """
        if "asp2a" in socket.gethostname():
            return "asp2a"
        else:
            return "asp2a"  # for dev purpose default

    def get_resources(self):
        """
        Returns resource specifications based on the machine.

        Returns:
            dict: A dictionary containing resource specifications.
        """
        if self.machine == "asp2a":
            return {
                "cards_per_node": 4,
                "cores_per_node": 128,
                "memory_per_node": 440,  # GB
                "net": "100 Gb/sec (4X EDR)",  # ibstatus
                "cpu": "AMD EPYC 7713 64-Core Processor",  # lscpu
                "gpu": "NVIDIA A100-SXM4-40GB",  # nvidia-smi --query-gpu name --format=csv
            }
        else:
            return None
