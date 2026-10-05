import re
import math
import os
import numpy as np
from perfpredict.utils.irrbz import irrbz
from perfpredict.utils.machine import MachineInfo
from perfpredict.utils.heuristics import HeuristicsManager
from perfpredict.apps.base import BasePredict
from perfpredict.model.predict import predict_vasp


class VASPPredict(BasePredict):
    """
    A class to predict computational resources for a VASP calculation.

    This class parses VASP input files (INCAR, KPOINTS, POSCAR, POTCAR)
    to gather information about the calculation and provides a recommendation
    for CPU and GPU resources.
    """

    def __init__(self, input="."):
        """
        Initializes the VASPPredictor.

        Args:
            input (str): The directory containing VASP input files.
        """
        super().__init__(input)
        if not os.path.isdir(self.input):
            raise ValueError(
                f"Input path '{self.input}' must be a directory for VASP predictions."
            )

        self.input_dir = self.input

        self.incar_path = os.path.join(self.input_dir, "INCAR")
        self.kpoints_path = os.path.join(self.input_dir, "KPOINTS")
        self.poscar_path = os.path.join(self.input_dir, "POSCAR")
        self.potcar_path = os.path.join(self.input_dir, "POTCAR")

        # Parsed data
        self.incar_data = {}
        self.num_kpoints = 0
        self.num_electrons = 0
        self.num_atoms = 0
        self.is_spin_polarized = False
        self.has_soc = False
        self.is_hybrid = False
        self.is_ldau = False
        self.unsupported_calc = False
        self.cell_volume = 0.0
        self.num_g_vectors = 0
        self.kmesh = None
        self.struct = None
        self.gam_shift = [0, 0, 0]

        self._parse_files()

    def predict(self, args):
        """
        Predicts resources based on the provided arguments and mode.
        Returns: (gpu_cards, cpu_nodes, cpu_cores)
        """
        if args.mode == "quick":
            return self.predict_resources()
        elif args.mode == "model":
            cpu_cores, gpu_cards = predict_vasp(args, self)
            return gpu_cards, None, cpu_cores
        else:
            raise ValueError(
                f"Invalid mode: {args.mode}. Valid options are 'quick' and 'model'."
            )

    def _get_vasp_exec(self) -> str:
        if self.has_soc:
            return "vasp_ncl"
        elif self.num_kpoints == 1:
            return "vasp_gam"
        else:
            return "vasp_std"

    def _parse_incar(self):
        """Parses the INCAR file to extract relevant parameters."""
        try:
            with open(self.incar_path, "r") as f:
                for line in f:
                    line = line.split("!")[0].split("#")[0].strip()  # Remove comments
                    if "=" in line:
                        key, value = [
                            x.split(";")[0].strip() for x in line.split("=", 1)
                        ]
                        self.incar_data[key.upper()] = value
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"INCAR file not found at {self.incar_path}"
            ) from exc

        # TODO enhancement: Add more error checking for incorrect input values
        # in the future.
        self.kpar = self._safe_int(self.incar_data.get("KPAR", "1"), 1)
        self.ncore = self._safe_int(self.incar_data.get("NCORE", "1"), 1)
        self.npar = self._safe_int(self.incar_data.get("NPAR", "1"), 1)
        self.nsim = self._safe_int(self.incar_data.get("NSIM", "4"), 4)
        self.algo = self.incar_data.get("ALGO", "Normal").upper().split(" ")[0]
        self.prec = self.incar_data.get("PREC", "Normal").upper().split(" ")[0]
        self.lreal = self.incar_data.get("LREAL", ".FALSE.").split(" ")[0]
        if (
            self.incar_data.get("LREAL", ".FALSE.").upper().split(" ")[0] == ".TRUE."
            or self.incar_data.get("LREAL", "False").upper().split(" ")[0] == "TRUE"
        ):
            self.lreal = ".TRUE."
        self.ismear = self._safe_int(self.incar_data.get("ISMEAR", "1"), 1)

        # Walltime estimation parameters
        self.nelm = self._safe_int(self.incar_data.get("NELM", "60"), 60)
        self.nsw = self._safe_int(self.incar_data.get("NSW", "0"), 0)

        # Check for unsupported calculation types
        self.ivdw = self._safe_int(self.incar_data.get("IVDW", "0"), 0)
        loptics = self.incar_data.get("LOPTICS", ".FALSE.").upper().split(" ")[0]
        lepsilon = self.incar_data.get("LEPSILON", ".FALSE.").upper().split(" ")[0]

        if (
            any(x in self.algo for x in ["GW", "BSE"])
            or loptics == ".TRUE."
            or lepsilon == ".TRUE."
        ):
            self.unsupported_calc = True
            raise NotImplementedError(
                "Unsupported calculation type: GW, BSE, and response function "
                "calculations are not yet implemented for prediction."
            )

        self.is_spin_polarized = self.incar_data.get("ISPIN", "1").split(" ")[0] == "2"
        if (
            self.incar_data.get("LSORBIT", ".FALSE.").upper().split(" ")[0] == ".TRUE."
            or self.incar_data.get("LSORBIT", "False").upper().split(" ")[0] == "TRUE"
        ):
            self.has_soc = True
        if (
            self.incar_data.get("LHFCALC", ".FALSE.").upper().split(" ")[0] == ".TRUE."
            or self.incar_data.get("LHFCALC", "False").upper().split(" ")[0] == "TRUE"
        ):
            self.is_hybrid = True
        if (
            self.incar_data.get("LDAU", ".FALSE.").upper().split(" ")[0] == ".TRUE."
            or self.incar_data.get("LDAU", "False").upper().split(" ")[0] == "TRUE"
        ):
            self.is_ldau = True

    def _parse_kpoints(self):
        """Parses the KPOINTS file to determine the total number of k-points."""
        try:
            with open(self.kpoints_path, "r") as f:
                lines = f.readlines()
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"KPOINTS file not found at {self.kpoints_path}"
            ) from exc

        if len(lines) < 4:
            raise ValueError("KPOINTS file has an invalid format.")

        mode = lines[2].strip().upper()
        if mode.startswith("A"):
            print(
                "WARNING: Automatic k-point generation is not supported yet.",
                "number of k-points will be set to 1.",
            )
            self.num_kpoints = 1
            # TODO enhancement: Implement automatic k-point generation
        elif mode.startswith("G") or mode.startswith("M"):
            try:
                kmesh = list(map(int, lines[3].strip().split()[0:3]))
                self.num_kpoints = kmesh[0] * kmesh[1] * kmesh[2]
            except (ValueError, IndexError) as err:
                raise ValueError("Invalid k-mesh format in KPOINTS file.") from err
            if mode.startswith("G"):
                self.gam_shift = [0, 0, 0]
            else:
                self.gam_shift = [1, 1, 1]
        elif mode.startswith("L"):
            try:
                k_per_segment = int(lines[1].strip())
                # Count non-empty lines after the header (first 4 lines)
                path_lines = [line for line in lines[4:] if line.strip()]
                # Each segment is defined by a pair of lines (start and end)
                num_segments = len(path_lines) // 2
                self.num_kpoints = k_per_segment * num_segments
            except (ValueError, IndexError) as err:
                raise ValueError(
                    "Invalid k-points per segment or path format."
                ) from err
        else:
            try:
                self.num_kpoints = int(lines[1].strip())
            except (ValueError, IndexError) as err:
                raise ValueError(
                    "Invalid manual k-point count in KPOINTS file."
                ) from err

        if mode.startswith("G") or mode.startswith("M"):
            return kmesh
        else:
            return None

    def _parse_poscar_and_potcar(self):
        """
        Parses POSCAR for atom counts and POTCAR for valence electrons (ZVAL).
        Calculates total number of atoms and electrons.
        """
        try:
            with open(self.poscar_path, "r") as f:
                lines = f.readlines()
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"POSCAR file not found at {self.poscar_path}"
            ) from exc

        scaling_factor = self._safe_float(lines[1].strip()[0], 1.0)
        try:
            lattice = np.array(
                [list(map(float, line.strip().split()[0:3])) for line in lines[2:5]]
            )
        except (ValueError, IndexError) as err:
            raise ValueError("Invalid lattice parameters in POSCAR.") from err
        lattice *= scaling_factor

        cross_product = [
            lattice[1][1] * lattice[2][2] - lattice[1][2] * lattice[2][1],
            lattice[1][2] * lattice[2][0] - lattice[1][0] * lattice[2][2],
            lattice[1][0] * lattice[2][1] - lattice[1][1] * lattice[2][0],
        ]
        self.cell_volume = abs(sum(lattice[0][i] * cross_product[i] for i in range(3)))

        # Atom counts can be on line 5 or 6 depending on format
        atom_counts_line = 6
        try:
            # Check if line 6 contains element symbols
            int(lines[5].strip().split()[0])
            atom_counts_line = 5
        except (ValueError, IndexError):
            pass

        element_symbols = lines[atom_counts_line - 1].strip().split()
        try:
            atom_counts = list(map(int, lines[atom_counts_line].strip().split()))
        except (ValueError, IndexError) as err:
            raise ValueError("Invalid atom counts in POSCAR.") from err
        self.num_atoms = sum(atom_counts)

        coord_line_num = atom_counts_line + 1
        try:
            coord_type_line = lines[coord_line_num].strip()
        except IndexError as err:
            raise ValueError(
                "POSCAR file ends prematurely before coordinate type."
            ) from err
        if coord_type_line.upper().startswith("S"):  # selective dynamics
            coord_line_num = atom_counts_line + 2
            try:
                coord_type_line = lines[coord_line_num].strip()
            except IndexError as err:
                raise ValueError(
                    "POSCAR file ends prematurely after selective dynamics flag."
                ) from err
        is_direct = coord_type_line.upper().startswith("D")

        pos, num = [], []
        start_coord_line = coord_line_num + 1
        current_atom_index = 0
        for symbol, count in zip(element_symbols, atom_counts, strict=True):
            for _i in range(count):
                line_index = start_coord_line + current_atom_index
                try:
                    coords = list(map(float, lines[line_index].strip().split()[:3]))
                except (ValueError, IndexError) as err:
                    raise ValueError(
                        f"Invalid coordinates at line {line_index + 1} in POSCAR."
                    ) from err
                pos.append(coords)
                num.append(element_symbols.index(symbol) + 1)
                current_atom_index += 1

        if not is_direct:
            inv_lattice = np.linalg.inv(lattice)
            pos = [np.dot(posi, inv_lattice) for posi in pos]

        # Parse POTCAR
        try:
            with open(self.potcar_path, "r") as f:
                potcar_content = f.read()
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"POTCAR file not found at {self.potcar_path}"
            ) from exc

        zval_values = []
        for val in re.findall(r"ZVAL\s*=\s*([\d\.]+)", potcar_content):
            try:
                zval_values.append(float(val))
            except ValueError as err:
                raise ValueError(f"Invalid ZVAL value '{val}' in POTCAR.") from err

        enmax_values = []
        for val in re.findall(r"ENMAX\s*=\s*([\d\.]+)", potcar_content):
            try:
                enmax_values.append(float(val))
            except ValueError as err:
                raise ValueError(f"Invalid ENMAX value '{val}' in POTCAR.") from err

        if enmax_values:
            self.max_enmax = max(enmax_values)

        if len(zval_values) != len(atom_counts):
            raise ValueError("Mismatch between number of species in POSCAR and POTCAR.")

        total_electrons = sum(
            zval * count for zval, count in zip(zval_values, atom_counts, strict=True)
        )

        # NELECT in INCAR overrides POTCAR calculation
        try:
            self.num_electrons = float(self.incar_data.get("NELECT", total_electrons))
        except (ValueError, TypeError):
            self.num_electrons = total_electrons

        return (lattice, np.array(pos), np.array(num))

    def _predict_g_vectors(self):
        """Predicts the number of G-vectors (plane waves) based on ENCUT and cell volume."""
        encut = None
        encut_str = self.incar_data.get("ENCUT")

        if encut_str:
            try:
                encut = float(encut_str.split()[0])
            except (ValueError, IndexError) as e:
                print(f"   - Could not parse ENCUT value from INCAR: {e}")
        else:
            encut = self.max_enmax
            print(f"   - Using ENMAX from POTCAR as ENCUT: {encut} eV")

        # Constant (hbar^2 / 2m_e) in units of eV * Angstrom^2
        HBAR2_OVER_2ME = 3.80998
        g_max = math.sqrt(encut / HBAR2_OVER_2ME)
        # Number of G-vectors ~ Volume_of_G_sphere / Volume_of_reciprocal_cell_unit
        self.num_g_vectors = int(self.cell_volume * g_max**3 / (6 * math.pi**2))
        if self.num_kpoints == 1:
            self.num_g_vectors = self.num_g_vectors / 2

    def _parse_files(self):
        """Runs all file parsing methods."""
        try:
            self._parse_incar()
            self.kmesh = self._parse_kpoints()
            self.struct = self._parse_poscar_and_potcar()
            self._predict_g_vectors()
            if (
                self.kmesh is not None
                and self.struct is not None
                and self.has_soc is False
            ):
                self.num_kpoints = irrbz(self.kmesh, self.struct, self.gam_shift)
        except (FileNotFoundError, ValueError, NotImplementedError) as e:
            print(f"Error during file parsing: {e}")
            self.unsupported_calc = True  # Treat parsing errors as unsupported

    def _print_warnings(self):
        if "KPAR" not in self.incar_data and self.num_kpoints > 1:
            print("WARNING: KPAR is not set in INCAR. It is recommended to set KPAR")
            print("         to achieve faster time-to-solution.")
            print(f"         Recommend to set KPAR = {int(self.num_kpoints)}")
        if "NSIM" not in self.incar_data:
            print("WARNING: NSIM is not set in INCAR. It is recommended to set NSIM")
            print(
                "         to achieve faster time-to-solution, especially for GPU runs."
            )
        if "NCORE" not in self.incar_data and "NPAR" not in self.incar_data:
            print(
                "WARNING: NCORE or NPAR is not set in INCAR. It is recommended to set NCORE/NPAR"
            )
            print("         to achieve faster time-to-solution.")
            print(
                "         (For GPU VASP, NCORE is ignored. You may disregard the warning in this case.)"
            )

        print("")

    def get_feats(self):
        """
        helper function to get features for regression modelling.
        """
        feats = {
            # dataset size info
            "N_at": self.num_atoms,
            "N_e": self.num_electrons,
            "N_k": self.num_kpoints,
            "N_g": self.num_g_vectors,
            # calculation features
            "is_hybrid": self.is_hybrid,
            "is_spin_polarized": self.is_spin_polarized,
            "has_soc": self.has_soc,
            "is_ldau": self.is_ldau,
            "ivdw": self.ivdw,
            "algo": self.algo,
            "prec": self.prec,
            "lreal": self.lreal,
            "ismear": self.ismear,
            # parallelisation and perf flags
            "kpar": self.kpar,
            "ncore": self.ncore,
            "nsim": self.nsim,
        }
        return feats

    def print_metadata(self):
        print("-------- Dataset size --------")
        if self.kmesh is not None and self.struct is not None and self.has_soc is False:
            print(f"   - # k-points in IBZ: {self.num_kpoints}")
        else:
            print(f"   - # k-points: {self.num_kpoints}")
        print(f"   - # atoms: {self.num_atoms}")
        print(f"   - # electrons: {int(self.num_electrons)}")

    def get_cmd(self, gpu_cards=None, cpu_nodes=None, cpu_cores=None):
        exec = self._get_vasp_exec()
        mach = MachineInfo()
        res = mach.get_resources()

        cmd_cpu, cmd_gpu = None, None

        if gpu_cards is not None:
            cmd_gpu = f"mpirun -np {int(gpu_cards)} --cpu-bind depth -d $OMP_NUM_THREADS {exec}"
        if cpu_nodes is not None:
            cmd_cpu = f"mpirun -np {int(cpu_nodes * res['cores_per_node'])} --cpu-bind depth -d $OMP_NUM_THREADS {exec}"
        elif cpu_cores is not None:
            cmd_cpu = f"mpirun -np {int(cpu_cores)} --cpu-bind depth -d $OMP_NUM_THREADS {exec}"
        # TODO generalise for other machines.

        return cmd_cpu, cmd_gpu

    def predict_resources(self, args=None):
        """
        Predicts the required resources and estimated walltime based on parsed data.
        Returns: (gpu_cards, cpu_nodes, cpu_cores, estimated_walltime)
        """
        if self.unsupported_calc:
            print(
                "\nCannot provide a prediction due to unsupported calculation type or parsing error."
            )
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

        # Total electronic steps = max(1, NSW) * NELM
        # If NSW=0, it's a single point calculation (1 ionic step)
        total_elec_steps = max(1, self.nsw) * self.nelm

        # Total estimated time in seconds
        estimated_seconds = time_per_elec_step * total_elec_steps

        # Convert to hours and apply a safety buffer (20%)
        estimated_hours = (estimated_seconds / 3600.0) * 1.2

        # Round up to nearest hour and cap at 24h
        walltime = math.ceil(estimated_hours)
        return min(walltime, 24)

    def _predict_general(self):

        gpu_cards, cpu_nodes, cpu_cores = None, None, None

        self.print_metadata()
        self._print_warnings()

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

        print("\n******************************************************************")
        print("")

        return gpu_cards, cpu_nodes, cpu_cores
