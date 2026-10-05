import os
import math
from perfpredict.utils.maths import nearest_power_of_2
from perfpredict.utils.machine import MachineInfo
from perfpredict.utils.heuristics import HeuristicsManager
from perfpredict.apps.base import BasePredict


class GromacsPredict(BasePredict):
    """
    A class to predict computational resources for a GROMACS simulation.

    This class parses GROMACS input files (.tpr and .gro) to gather information
    about the system size and provides recommendations for CPU and GPU resources.
    """

    def __init__(self, input="."):
        """
        Initializes the GromacsPredictor.

        Args:
            input (str): The directory containing GROMACS input files.
        """
        super().__init__(input)
        if not os.path.isdir(self.input):
            raise ValueError(
                f"Input path '{self.input}' must be a directory for GROMACS predictions."
            )
        self.input_dir = self.input

        # Parsed data
        self.num_atoms = 0
        self.box_volume = 0.0
        self.unsupported_calc = False

        self._parse_files()

    def predict(self, args):
        """
        Predicts resources based on the provided arguments and mode.
        Returns: (gpu_cards, cpu_nodes, cpu_cores)
        """
        if args.mode == "model":
            print("\nWARNING: ML model prediction is not yet available for GROMACS.")
            print("Falling back to heuristic predictions (quick mode).\n")

        return self.predict_resources()

    def _parse_gro(self, file_path):
        """
        Parses a .gro file to get the number of atoms and box dimensions.
        GROMACS .gro files are text-based.
        """
        try:
            with open(file_path, "r") as f:
                lines = f.readlines()
                if not lines:
                    return 0, 0.0

                # The second line typically contains the number of atoms
                try:
                    num_atoms = int(lines[1].strip())
                except (ValueError, IndexError) as e:
                    print(f"Error parsing atom count in .gro file: {e}")
                    return 0, 0.0

                # The last line typically contains the box dimensions
                last_line = lines[-1].strip().split()
                if len(last_line) >= 3:
                    try:
                        a, b, c = map(float, last_line[:3])
                        volume = a * b * c
                    except ValueError as e:
                        print(f"Error parsing box dimensions in .gro file: {e}")
                        return num_atoms, 0.0
                else:
                    volume = 0.0

                return num_atoms, volume
        except (FileNotFoundError, ValueError, IndexError) as e:
            print(f"Error parsing .gro file: {e}")
            return 0, 0.0

    def _parse_tpr(self, file_path):
        """
        Parses a binary .tpr file.
        Since we don't have gmx dump, we implement a basic binary read for
        the atom count and box size if possible, but as .tpr is a complex
        binary format, we'll focus on the .gro as a fallback or look for
        specific patterns.

        Actually, for robustness without gmx tools, if .gro is missing,
        we might need a more sophisticated binary parser.
        However, for this implementation, we will prioritize .gro
        and provide a skeleton for .tpr that might be expanded.
        """
        # In a real scenario, we'd use a library or specific offsets.
        # For now, we'll return 0, 0.0 and rely on .gro if available.
        # If we strictly need .tpr and .gro is missing, we mark as unsupported.
        return 0, 0.0

    def _parse_files(self):
        """Attempts to parse .gro and .tpr files to get system information."""
        gro_file = None
        tpr_file = None

        for f in os.listdir(self.input_dir):
            if f.endswith(".gro"):
                gro_file = os.path.join(self.input_dir, f)
            elif f.endswith(".tpr"):
                tpr_file = os.path.join(self.input_dir, f)

        # Try .gro first as it is text-based and reliable to parse
        if gro_file:
            self.num_atoms, self.box_volume = self._parse_gro(gro_file)
        elif tpr_file:
            # Binary .tpr parsing is complex; if we only have .tpr and no .gro,
            # we might not be able to extract atom count accurately without gmx.
            # But we'll try if a helper is available.
            self.num_atoms, self.box_volume = self._parse_tpr(tpr_file)

        if self.num_atoms == 0:
            self.unsupported_calc = True
            print(
                "Error: Could not find a valid .gro or .tpr file with atom information."
            )

    def get_feats(self):
        """
        helper function to get features for regression modelling.
        """
        return {
            "N_at": self.num_atoms,
            "box_volume": self.box_volume,
        }

    def print_metadata(self):
        print("-------- Dataset size --------")
        print(f"   - # atoms: {self.num_atoms}")
        if self.box_volume > 0:
            print(f"   - Box Volume: {self.box_volume:.2f} nm^3")

    def get_cmd(self, gpu_cards=None, cpu_nodes=None, cpu_cores=None):
        mach = MachineInfo()
        res = mach.get_resources()

        cmd_cpu, cmd_gpu = None, None

        # GROMACS typically uses gmx mdrun
        # If GPU is requested, we use -nb gpu -pme gpu (standard for modern GROMACS)
        gpu_flags = "-nb gpu -pme gpu" if gpu_cards is not None else ""

        if gpu_cards is not None:
            # For GPU runs, typically use external MPI across cards/nodes
            cmd_gpu = f"mpirun -np {int(gpu_cards)} gmx_mpi mdrun {gpu_flags}"

        if cpu_nodes is not None:
            # Multi-node running: use external-MPI
            np_val = int(cpu_nodes * res["cores_per_node"])
            cmd_cpu = f"mpirun -np {np_val} gmx_mpi mdrun"
        elif cpu_cores is not None:
            # Single-node running: recommend thread-MPI
            cmd_cpu = f"gmx mdrun -nt {int(cpu_cores)}"

        return cmd_cpu, cmd_gpu

    def predict_resources(self):
        """
        Predicts the required resources based on the number of atoms.
        """
        if self.unsupported_calc:
            print(
                "\nCannot provide a prediction due to missing or invalid input files."
            )
            return None, None, None

        return self._predict_general()

    def _predict_general(self):
        """
        Provides recommendations based on GROMACS scaling heuristics.
        GROMACS is highly efficient.
        Typical guideline: ~1000-5000 atoms per core for good efficiency.
        """
        gpu_cards, cpu_nodes, cpu_cores = None, None, None

        self.print_metadata()

        print("******************************************************************")
        print("\n>>> Resource recommendations:")

        # CPU Recommendation
        # Heuristic: 1 core per 5000 atoms for mid-size, 1000 for small.
        if self.num_atoms >= 100000:
            # For very large systems, suggest nodes
            # Assume 1 node per 250k atoms
            cpu_nodes = math.ceil(self.num_atoms / 250000)
            print(f"   - CPU Recommendation: {int(cpu_nodes)} CPU node(s).")
            print("     (Heuristic: 1 node per 250k atoms)")
        else:
            # Suggest cores
            # 1 core per 5000 atoms, minimum 8 cores
            cpu_cores = max(8, nearest_power_of_2(self.num_atoms // 5000))
            print(f"   - CPU Recommendation: {int(cpu_cores)} CPU core(s).")
            print("     (Heuristic: ~5k atoms per core)")

        # GPU Recommendation
        # GROMACS GPU acceleration is very effective.
        # Heuristic: 1 GPU per 100k atoms is often sufficient for many systems,
        # but for smaller ones, 1 GPU is enough.
        # GPU label comes from the active site profile; fall back to a
        # generic label when the site is unknown or not tuned yet.
        gpu_label = "GPU"
        try:
            gpu_label = HeuristicsManager(
                site_id=MachineInfo().machine
            ).profile.gpu_type
        except (NotImplementedError, ValueError):
            pass

        if self.num_atoms >= 100000:
            gpu_cards = math.ceil(self.num_atoms / 100000)
            print(f"   - GPU Recommendation: {int(gpu_cards)} {gpu_label} card(s).")
            print("     (Heuristic: 1 GPU per 100k atoms)")
        elif self.num_atoms > 0:
            gpu_cards = 1
            print(f"   - GPU Recommendation: 1 {gpu_label} card(s).")
            print("     (Heuristic: 1 GPU is sufficient for < 100k atoms)")

        print("\n******************************************************************")
        print("")

        return gpu_cards, cpu_nodes, cpu_cores
