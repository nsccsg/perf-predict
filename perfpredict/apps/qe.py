import re
import math
import os
import numpy as np
from perfpredict.utils.irrbz import irrbz
from perfpredict.utils.machine import MachineInfo
from perfpredict.utils.heuristics import HeuristicsManager
from perfpredict.apps.base import BasePredict
from perfpredict.model.predict import predict_qe


class QEPredict(BasePredict):
    """
    A class to predict computational resources for a Quantum ESPRESSO calculation.

    This class parses QE input files to gather information about the calculation
    and provides a recommendation for CPU and GPU resources.
    """

    def __init__(self, input="."):
        """
        Initializes the QEPredictor.

        Args:
            input (str): Path to the QE input file or directory.
        """
        super().__init__(input)

        # Parsed data
        self.input_data = {}
        self.num_kpoints = 0
        self.num_electrons = 0
        self.num_atoms = 0
        self.is_spin_polarized = False
        self.has_soc = False
        self.is_hybrid = False
        self.unsupported_calc = False
        self.cell_volume = 0.0
        self.num_g_vectors = 0
        self.kmesh = None
        self.struct = None
        self.lattice = None
        self.gam_shift = [0, 0, 0]
        self.atom_species = []

        self.input_file = self._resolve_input_file()
        self.pseudo_dir = None

        if self.input_file:
            self._parse_files()
        else:
            self.unsupported_calc = True

    def predict(self, args):
        """
        Predicts resources based on the provided arguments and mode.
        Returns: (gpu_cards, cpu_nodes, cpu_cores)
        """
        if args.mode == "quick":
            return self.predict_resources()
        elif args.mode == "model":
            cpu_cores, gpu_cards = predict_qe(args, self)
            return gpu_cards, None, cpu_cores
        else:
            raise ValueError(
                f"Invalid mode: {args.mode}. Valid options are 'quick' and 'model'."
            )

    def _resolve_input_file(self):
        """Resolves the input path to a specific .in file."""
        if os.path.isfile(self.input):
            return self.input

        if os.path.isdir(self.input):
            for f in os.listdir(self.input):
                if f.endswith(".in") or f == "in":
                    return os.path.join(self.input, f)

        return None

    def _get_qe_exec(self) -> str:
        # Simplified exec mapping for QE
        return "pw.x"

    def _parse_namelist_block(self, block_text):
        """
        Parse QE namelist blocks (&control, &system, etc.)
        Handles multiple key=value pairs on the same line.
        """
        pattern = re.compile(
            r"([A-Za-z_]\w*(?:\(\d+\))?)\s*=\s*"
            r"("
            r"'[^']*'"
            r'|"[^"]*"'
            r"|[^,\n/]+"
            r")",
            re.I,
        )

        for key, value in pattern.findall(block_text):
            self.input_data[key.lower()] = value.strip().strip("'\"")

    def _parse_input(self):
        """Parses the QE input file to extract relevant parameters."""
        try:
            with open(self.input_file, "r") as f:
                content = f.read()
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"QE input file not found at {self.input_file}"
            ) from exc

        # Extract &control and &system blocks
        control_block = re.search(
            r"&control\s*(.*?)^\s*/\s*$", content, re.S | re.I | re.M
        )
        system_block = re.search(r"&system\s*(.*?)\s*/", content, re.S | re.I)

        if control_block:
            self._parse_namelist_block(control_block.group(1))

        # Check if this is a pw.x calculation based on the 'calculation' tag in &control
        calc_type = self.input_data.get("calculation", "").lower()
        if (
            calc_type != "scf"
            and calc_type != "nscf"
            and calc_type != "bands"
            and calc_type != "relax"
            and calc_type != "vc-relax"
            and calc_type != "md"
            and calc_type != "vc-md"
        ):
            # This is a simple heuristic to identify pw.x. If it's not one of these, it might be PP or PH.
            pass

        # Resolve pseudo_dir relative to the QE input directory
        pseudo_dir = self.input_data.get("pseudo_dir", "")

        if pseudo_dir:
            pseudo_dir = pseudo_dir.strip().strip("'\"")

            if os.path.isabs(pseudo_dir):
                self.pseudo_dir = os.path.normpath(pseudo_dir)
            else:
                self.pseudo_dir = os.path.normpath(os.path.join(self.input, pseudo_dir))
        else:
            self.pseudo_dir = self.input

        if system_block:
            self._parse_namelist_block(system_block.group(1))

        # electron_maxstep lives in &ELECTRONS
        electrons_block = re.search(r"&electrons\s*(.*?)\s*/", content, re.S | re.I)
        if electrons_block:
            self._parse_namelist_block(electrons_block.group(1))

        # Key parameters
        self.num_atoms = self._safe_int(self.input_data.get("nat", 0))
        self.num_electrons = self._safe_int(self.input_data.get("nelec", 0))

        # ecutwfc for G-vector estimation
        self.ecutwfc = self._safe_float(self.input_data.get("ecutwfc", 0))

        # Walltime estimation parameters
        # electron_maxstep: max number of SCF iterations per ionic step
        #   (in &ELECTRONS, QE default 100)
        # nstep: number of ionic steps for relax/MD runs (in &CONTROL,
        #   QE default 1 for scf/nscf/bands, 50 otherwise)
        self.electron_maxstep = self._safe_int(
            self.input_data.get("electron_maxstep", "100"), 100
        )
        calc_type = self.input_data.get("calculation", "scf").lower().strip()
        default_nstep = "1" if calc_type in {"scf", "nscf", "bands"} else "50"
        self.nstep = self._safe_int(
            self.input_data.get("nstep", default_nstep), int(default_nstep)
        )

        # Spin polarization
        nspin = self._safe_int(self.input_data.get("nspin", 1), 1)
        self.is_spin_polarized = nspin == 2

        # SOC (often indicated by ls SOC or similar in specific versions,
        # but typically checked via noncolinear magnets)
        # Need to check the logic based on the code
        ncl = self.input_data.get("noncolin", ".false.").lower() == ".true."
        soc = self.input_data.get("lspinorb", ".false.").lower() == ".true."
        self.has_soc = ncl or soc

        # Hybrid functional (usually indicated by mixing_beta or specific flags in hybrid setups)
        input_dft = self.input_data.get("input_dft", "").lower()
        # For now assume following xc:
        if input_dft in ["hse", "pbe0", "b3lyp*"]:
            self.is_hybrid = True

    def _parse_kpoints(self):
        """Parses the K_POINTS block and utilizes irrbz for irreducible k-points."""
        try:
            with open(self.input_file, "r") as f:
                content = f.read()
        except FileNotFoundError:
            return None

        kpoints_block = re.search(
            r"K_POINTS\s*(.*?)(?=\n\s*\n|ATOMIC_POSITIONS|CELL_PARAMETERS|$)",
            content,
            re.S | re.I,
        )
        if not kpoints_block:
            # Default to 1 if not found
            self.num_kpoints = 1
            return None

        block_content = kpoints_block.group(1).strip().strip("{}")
        lines = block_content.splitlines()

        if not lines:
            self.num_kpoints = 1
            return None

        first_line = lines[0].strip().strip("(){} ").upper()
        if first_line == "AUTOMATIC":
            # Expected format: 2 2 2 0 0 0
            try:
                kmesh_full = list(map(int, lines[1].strip().split()))
                kmesh = kmesh_full[:3]
                gam_shift = kmesh_full[3:6] if len(kmesh_full) >= 6 else [0, 0, 0]

                # Use irrbz to find the number of irreducible k-points
                if self.struct is not None:
                    self.num_kpoints = irrbz(kmesh, self.struct, gam_shift)
                else:
                    # Fallback to full mesh if structure is not parsed yet
                    self.num_kpoints = kmesh[0] * kmesh[1] * kmesh[2]

                self.kmesh = kmesh
                self.gam_shift = gam_shift
                return kmesh
            except (ValueError, IndexError):
                self.num_kpoints = 1
                return None
        elif (
            any(
                keyword in first_line
                for keyword in ["TPIBA_B", "CRYSTAL_B", "TPIBA_C", "CRYSTAL_C"]
            )
            or "BANDS" in first_line
        ):
            # Case for band structure calculations with high symmetry lines
            # For bands, the weights represent the number of interpolated points.
            # Total k-points = sum of weights of all points except the last one.
            try:
                # The second line should be the number of high-symmetry points (nks)
                n_high_sym_pts = int(lines[1].strip())
                total_k_points = 0
                # Iterate through the points and sum their weights (the 4th column)
                for i in range(2, 2 + n_high_sym_pts):
                    if i < len(lines):
                        parts = lines[i].strip().split()
                        if len(parts) >= 4:
                            total_k_points += int(parts[3])

                self.num_kpoints = (
                    total_k_points if total_k_points > 0 else n_high_sym_pts
                )
            except (ValueError, IndexError):
                self.num_kpoints = 1
                return None
        else:
            # Manual list: first line is number of points
            try:
                self.num_kpoints = int(first_line)
            except ValueError:
                self.num_kpoints = 1
            return None

    def _parse_structure(self):
        """Parses ATOMIC_POSITIONS and CELL_PARAMETERS."""
        try:
            with open(self.input_file, "r") as f:
                content = f.read()
        except FileNotFoundError:
            return None

        # Cell parameters
        cell_match = re.search(
            r"CELL_PARAMETERS\s*(.*?)\s*\n(.*?)(?=\n\s*\n|ATOMIC_POSITIONS|$)",
            content,
            re.S | re.I,
        )
        lattice = None
        if cell_match:
            unit = (
                cell_match.group(1).lower().strip()
                if cell_match.group(1)
                else "angstrom"
            )
            lattice_lines = cell_match.group(2).strip().splitlines()
            lattice_raw = []
            for line in lattice_lines:
                if line.strip() and not line.strip().startswith("#"):
                    try:
                        lattice_raw.append(list(map(float, line.split())))
                    except (ValueError, IndexError):
                        continue

            if lattice_raw:
                lattice = np.array(lattice_raw)
                # Scale lattice based on units
                if unit == "alat":
                    a = self._safe_float(self.input_data.get("celldm(1)", 1.0), 1.0)
                    lattice = lattice * a
                elif unit == "bohr":
                    lattice = lattice * 0.529177

                # Volume calculation
                self.cell_volume = abs(np.linalg.det(lattice))
        else:
            # Fallback for cases where CELL_PARAMETERS might be missing but ibrav is present
            ibrav = self._safe_int(self.input_data.get("ibrav", 0))
            celldm1 = self._safe_float(self.input_data.get("celldm(1)", 0))
            if ibrav != 0 and celldm1 != 0:
                # Volume factors for ibrav values (V = factor * celldm(1)^3)
                # Based on Quantum ESPRESSO ibrav definitions
                ibrav_factors = {
                    1: 1.0,  # Simple cubic
                    2: 0.25,  # Face-centered cubic
                    3: 0.5,  # Body-centered cubic
                    4: math.sqrt(3) / 2,  # Hexagonal (approx)
                    5: 1.0,  # Rhombohedral
                    6: 0.25,  # Rhombohedral (primitive)
                    7: 0.5,  # Hexagonal (primitive)
                    8: 0.25,  # Cubic (face-centered)
                    9: 0.5,  # Cubic (body-centered)
                    10: 1.0,  # Tetragonal
                    11: 1.0,  # Tetragonal
                    12: 0.5,  # Orthorhombic
                    13: 1.0,  # Orthorhombic
                    14: 1.0,  # Triclinic
                }
                factor = ibrav_factors.get(ibrav, 1.0)
                self.cell_volume = (celldm1**3) * factor

        # Parse atomic positions for irrbz
        pos_match = re.search(
            r"ATOMIC_POSITIONS\s*(.*?)\s*\n(.*?)(?=\n(?:K_POINTS|CELL_PARAMETERS|CONSTRAINTS|OCCUPATIONS|ATOMIC_FORCES|$))",
            content,
            re.S | re.I,
        )
        if pos_match:
            unit = (
                pos_match.group(1).lower().strip() if pos_match.group(1) else "angstrom"
            )
            pos_lines = pos_match.group(2).strip().splitlines()
            positions = []
            atoms = []
            for line in pos_lines:
                if not line.strip() or line.strip().startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 4:
                    atoms.append(parts[0])
                    try:
                        positions.append(list(map(float, parts[1:4])))
                    except (ValueError, IndexError):
                        continue

            if atoms:
                pos_array = np.array(positions)
                # Scale positions based on units
                if unit == "alat":
                    a = self._safe_float(self.input_data.get("celldm(1)", 1.0), 1.0)
                    pos_array = pos_array * a
                elif unit == "bohr":
                    pos_array = pos_array * 0.529177

                if lattice is not None:
                    numbers = [1] * len(atoms)
                    self.struct = (lattice, pos_array, np.array(numbers))

                self.atom_species = atoms

        return None

    def _predict_g_vectors(self):
        """Predicts the number of G-vectors based on ecutwfc and cell volume."""
        if self.ecutwfc == 0:
            self.num_g_vectors = 0
            return

        # Constant (hbar^2 / 2m_e) in units of eV * Angstrom^2
        HBAR2_OVER_2ME = 3.80998
        g_max = math.sqrt(self.ecutwfc / HBAR2_OVER_2ME)
        # Number of G-vectors ~ Volume_of_G_sphere / Volume_of_reciprocal_cell_unit
        self.num_g_vectors = int(self.cell_volume * g_max**3 / (6 * math.pi**2))
        if self.num_kpoints == 1:
            self.num_g_vectors = self.num_g_vectors / 2

        # Ensure it's an integer for the final result
        self.num_g_vectors = int(self.num_g_vectors)

    def _parse_files(self):
        """Runs all file parsing methods."""
        try:
            self._parse_input()
            self._parse_structure()
            self._parse_atomic_species()
            if self.num_electrons == 0:
                self._calculate_electrons()
            self._parse_kpoints()
            self._predict_g_vectors()
        except Exception as e:
            print(f"Error during file parsing: {e}")
            self.unsupported_calc = True

    def _parse_atomic_species(self):
        """Parses the ATOMIC_SPECIES block and maps species to PP files."""
        try:
            with open(self.input_file, "r") as f:
                content = f.read()
        except FileNotFoundError:
            return {}

        species_map = {}
        match = re.search(
            r"ATOMIC_SPECIES\s*(.*?)(?=\n\s*\n|K_POINTS|CELL_PARAMETERS|ATOMIC_POSITIONS|$)",
            content,
            re.S | re.I,
        )
        if match:
            block = match.group(1).strip()
            for line in block.splitlines():
                parts = line.strip().split()
                if len(parts) >= 3:
                    species, pp_file = parts[0], parts[2]
                    species_map[species] = pp_file

        self.species_pp_map = species_map
        return species_map

    def _get_valence_from_pp(self, pp_file):
        """Extract z_valence from modern and legacy UPF pseudopotentials."""
        pseudo_dir = getattr(self, "pseudo_dir", None)
        if not pseudo_dir:
            pseudo_dir = getattr(self, "input", ".")
        pp_path = os.path.join(pseudo_dir, pp_file)

        try:
            with open(pp_path, "r") as f:
                content = f.read()

            # Modern UPF format:
            # z_valence="4.0"
            match = re.search(r'z_valence\s*=\s*"?([^"\s\n]+)"?', content, re.I)
            if match:
                return int(round(float(match.group(1))))

            # Legacy UPF formats
            for line in content.splitlines():
                if "z valence" in line.lower():
                    nums = re.findall(r"[+-]?\d+(?:\.\d+)?", line)
                    if nums:
                        return int(round(float(nums[0])))

        except (FileNotFoundError, ValueError, OSError):
            pass

        return 0

    def _calculate_electrons(self):
        """Sums valence electrons for all atoms in the system."""
        if not hasattr(self, "species_pp_map"):
            self._parse_atomic_species()

        total_electrons = 0
        for species in self.atom_species:
            pp_file = self.species_pp_map.get(species)
            if pp_file:
                valence = self._get_valence_from_pp(pp_file)
                total_electrons += valence
            else:
                print(f"WARNING: No PP file mapping for species {species}.")

        self.num_electrons = total_electrons

    def get_feats(self):
        """helper function to get features for regression modelling."""
        return {
            "N_at": self.num_atoms,
            "N_e": self.num_electrons,  # Not explicitly parsed yet, could be summed from species
            "N_k": self.num_kpoints,
            "N_g": self.num_g_vectors,
            "is_hybrid": self.is_hybrid,
            "is_spin_polarized": self.is_spin_polarized,
            "has_soc": self.has_soc,
            "ecutwfc": self.ecutwfc,
        }

    def print_metadata(self):
        print("-------- Dataset size --------")
        print(f"   - # k-points: {self.num_kpoints}")
        print(f"   - # atoms: {self.num_atoms}")
        print(f"   - # electrons: {int(self.num_electrons)}")
        print(f"   - ecutwfc: {self.ecutwfc}")

    def get_cmd(self, gpu_cards=None, cpu_nodes=None, cpu_cores=None):
        exec = self._get_qe_exec()
        mach = MachineInfo()
        res = mach.get_resources()

        cmd_cpu, cmd_gpu = None, None

        # K-point parallelization flag -nk
        # We recommend -nk if the number of irreducible k-points is a divisor of the total MPI ranks
        def get_nk_flag(total_ranks):
            if self.num_kpoints > 1 and total_ranks % self.num_kpoints == 0:
                return f"-nk {self.num_kpoints}"
            return ""

        if gpu_cards is not None:
            ranks = int(gpu_cards)
            cmd_gpu = f"mpirun -np {ranks} {exec} {get_nk_flag(ranks)}".strip()
        if cpu_nodes is not None:
            ranks = int(cpu_nodes * res["cores_per_node"])
            cmd_cpu = f"mpirun -np {ranks} {exec} {get_nk_flag(ranks)}".strip()
        elif cpu_cores is not None:
            ranks = int(cpu_cores)
            cmd_cpu = f"mpirun -np {ranks} {exec} {get_nk_flag(ranks)}".strip()

        return cmd_cpu, cmd_gpu

    def predict_resources(self):
        if self.unsupported_calc:
            print("\nCannot provide a prediction due to parsing error.")
            return None, None, None, None

        gpu_cards, cpu_nodes, cpu_cores = self._predict_general()
        walltime = self.estimate_walltime()

        return gpu_cards, cpu_nodes, cpu_cores, walltime

    def estimate_walltime(self) -> int:
        """
        Estimates the required walltime in hours based on a rough scaling law.
        Returns: walltime in hours (capped at 24h).
        """
        # Base cost per electronic step (seconds) - very rough first-cut heuristic
        # This should be tuned based on actual historical data.
        BASE_COST = 0.01

        # scaling factor: Time ~ electrons * k-points
        # We use a conservative estimate for the cost of one electronic step
        time_per_elec_step = BASE_COST * self.num_electrons * self.num_kpoints

        # Ionic runs (relax/MD) repeat an SCF cycle every ionic step.
        # For scf/nscf/bands, nstep is ignored by pw.x, so only 1 "ionic" step.
        calc_type = self.input_data.get("calculation", "scf").lower().strip()
        if calc_type in {"relax", "vc-relax", "md", "vc-md"}:
            ionic_steps = max(1, self.nstep)
        else:
            ionic_steps = 1

        # Total electronic steps = ionic steps * SCF steps per ionic step
        total_elec_steps = ionic_steps * self.electron_maxstep

        # Total estimated time in seconds
        estimated_seconds = time_per_elec_step * total_elec_steps

        # Convert to hours and apply a safety buffer (20%)
        estimated_hours = (estimated_seconds / 3600.0) * 1.2

        # Round up to nearest hour, minimum 1h, and cap at 24h
        # (minimum 1h in case electron count could not be determined)
        walltime = max(1, math.ceil(estimated_hours))
        return min(walltime, 24)

    def _predict_general(self):
        gpu_cards, cpu_nodes, cpu_cores = None, None, None
        self.print_metadata()

        # Get resource recommendations from the HeuristicsManager
        hm = HeuristicsManager(site_id=MachineInfo().machine)
        gpu_cards, cpu_nodes, cpu_cores, desc = hm.predict_resources(
            self.num_atoms, self.num_kpoints, self.is_hybrid, self.has_soc
        )

        print("******************************************************************")
        print("\n>>> Resource recommendations:")

        # CPU recommendation
        if cpu_nodes is not None:
            print(f"   - CPU Recommendation: {int(cpu_nodes)} CPU node(s).")
            print(f"     ({desc.get('cpu')})")
        elif cpu_cores is not None:
            print(f"   - CPU Recommendation: {int(cpu_cores)} CPU core(s).")
            print(f"     ({desc.get('cpu')})")

        # GPU recommendation
        if "gpu_warn" in desc:
            print("   - GPU Recommendation:")
            print(f"     {desc['gpu_warn']}")
        elif gpu_cards is not None:
            print(f"   - GPU Recommendation: {int(gpu_cards)} card(s).")
            print(f"     ({desc.get('gpu')})")

        # Walltime recommendation
        walltime = self.estimate_walltime()
        print(f"   - Estimated Walltime: {walltime} hour(s).")
        print(
            f"     (Based on calculation={self.input_data.get('calculation', 'scf')}, "
            f"electron_maxstep={self.electron_maxstep}, nstep={self.nstep})"
        )

        print("\n******************************************************************")
        print("")
        return gpu_cards, cpu_nodes, cpu_cores
