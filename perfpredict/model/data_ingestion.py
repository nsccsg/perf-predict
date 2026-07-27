import re
import os
import pandas as pd
from perfpredict.utils.parser import parse_args
from perfpredict.apps.vasp import VASPPredict
from perfpredict.utils.machine import MachineInfo
import logging


def parse_outcar(filepath="OUTCAR"):
    """
    Parses a VASP OUTCAR file for processor count, run type (CPU/GPU),
    and timing information.
    """

    procs, threads, avg_loop = None, None, None
    is_gpu = 0
    temp_e_steps = 0
    avg_loop = 0.0
    loop_time = 0.0
    force_stress_time = 0.0

    re_procs = re.compile(
        r"running\s+(\d+)\s+mpi-ranks, with\s+(\d+)\s+threads/rank, on\s+(\d+)\s+nodes"
    )
    re_gpu = re.compile(r"OpenACC")
    re_e_steps_1 = re.compile(r"Iteration      1\(\s*(\d+)\s*\)")
    re_ion_time = re.compile(r"LOOP\+.*real time\s+([\d.]+)")
    re_e_time = re.compile(r"LOOP\:.*real time\s+([\d.]+)")

    forces_list = [r"FORLOC", r"FORHF", r"FORCOR", r"FORHAR", r"STRESS"]
    re_str_partial = r".*real time\s+([\d.]+)"

    found_gpu, found_procs, found_loop = False, False, False

    with open(filepath, "r") as f:
        for line in f:
            if not found_loop:
                if not found_procs:
                    match = re_procs.search(line)
                    if match:
                        procs = match.group(1)
                        threads = match.group(2)
                        nodes = match.group(3)
                        found_procs = True
                        continue

                if not found_gpu:
                    match = re_gpu.search(line)
                    if match:
                        is_gpu = 1
                        found_gpu = True
                        continue

                match_e1 = re_e_steps_1.search(line)
                if match_e1:
                    found_gpu = True  # no need to find GPU line any more at this point.
                    temp_e_steps = int(match_e1.group(1))
                    continue  # The time is on a following line

                match_e_time = re_e_time.search(line)
                if match_e_time:
                    loop_time += float(match_e_time.group(1))
                    continue

                for force in forces_list:
                    re_for = re.compile(force + re_str_partial)
                    match_for = re_for.search(line)
                    if match_for:
                        force_stress_time += float(match_for.group(1))
                        continue

                match_time = re_ion_time.search(line)
                if match_time:
                    avg_loop = loop_time / temp_e_steps
                    found_loop = True
                    break

    if avg_loop > 0:
        return procs, threads, nodes, avg_loop, is_gpu, force_stress_time
    else:
        print(
            "Avg. Time per Electronic Step: Not available (timing info for last step not found)"
        )
        return None, None, None, None, None, None


def parse_qe_output(filepath):
    """
    Parses a Quantum ESPRESSO output file for processor count and timing information.
    """
    procs, loop_time = None, None
    is_gpu = 0

    try:
        with open(filepath, "r") as f:
            content = f.read()

            # Processor count
            proc_match = re.search(
                r"running on\s+(\d+)\s+processor cores", content, re.I
            )
            if proc_match:
                procs = proc_match.group(1)
            else:
                # Fallback to MPI processes * threads
                mpi_match = re.search(
                    r"Number of MPI processes:\s+(\d+)", content, re.I
                )
                thr_match = re.search(r"Threads/MPI process:\s+(\d+)", content, re.I)
                if mpi_match and thr_match:
                    procs = str(int(mpi_match.group(1)) * int(thr_match.group(1)))

            # Timing information for the core 'electrons' part
            # Example: electrons    :    268.21s CPU    298.10s WALL (       1 calls)
            time_match = re.search(
                r"electrons\s*:\s*[\d.]+s\s+CPU\s+([\d.]+)s\s+WALL\s*\(\s*(\d+)\s*calls\)",
                content,
                re.I,
            )
            if time_match:
                wall_time = float(time_match.group(1))
                num_calls = int(time_match.group(2))
                if num_calls > 0:
                    loop_time = wall_time / num_calls

            if "GPU acceleration is ACTIVE" in content or "cuda" in content.lower():
                is_gpu = 1
    except Exception as e:
        logging.error(f"Error parsing QE output {filepath}: {e}")

    return procs, loop_time, is_gpu


def parse_vasp_directory(calc_dir):
    """Parses a single VASP directory for features and target."""
    try:
        outcar = os.path.join(calc_dir, "OUTCAR")
        feats = VASPPredict(input=calc_dir).get_feats()
        nproc, threads, nodes, loop_time, is_gpu, force_stress_time = parse_outcar(
            outcar
        )

        if loop_time is None:
            logging.warning(f"Could not find CPU time in: {calc_dir}")
            return None
        out_feats = {
            "nproc": nproc,
            "threads": threads,
            "nodes": nodes,
            "is_gpu": is_gpu,
            "loop_time": loop_time,
            "force_stress_time": force_stress_time,
        }
        feats.update(out_feats)
        return feats

    except Exception as e:
        logging.error(f"Failed to parse {calc_dir}: {e}")
        return None


def parse_qe_directory(calc_dir):
    """Parses a single QE directory for features and target."""
    try:
        output_file = None
        for f in os.listdir(calc_dir):
            if f.endswith(".out"):
                output_file = os.path.join(calc_dir, f)
                break

        if not output_file:
            logging.warning(f"No .out file found in: {calc_dir}")
            return None

        from perfpredict.apps.qe import QEPredict

        # Find an input file in the directory to pass to QEPredict
        input_file = None
        for f in os.listdir(calc_dir):
            if f.endswith(".in") or f == "in":
                input_file = os.path.join(calc_dir, f)
                break

        if not input_file:
            logging.warning(f"No input file found in: {calc_dir}")
            return None

        feats = QEPredict(input=input_file).get_feats()
        procs, loop_time, is_gpu = parse_qe_output(output_file)

        if loop_time is None:
            logging.warning(f"Could not find timing info in: {output_file}")
            return None

        out_feats = {
            "nproc": procs,
            "loop_time": loop_time,
            "is_gpu": is_gpu,
        }
        feats.update(out_feats)
        return feats

    except Exception as e:
        logging.error(f"Failed to parse {calc_dir}: {e}")
        return None


def ingest_data():
    args = parse_args()
    mach = MachineInfo()
    res = mach.get_resources()
    base_archive_dir = args.input_dir
    all_calc_dirs = [
        os.path.join(base_archive_dir, d) for d in os.listdir(base_archive_dir)
    ]

    all_data = []
    for calc_dir in all_calc_dirs:
        if os.path.isdir(calc_dir):
            if args.app == "vasp":
                data_point = parse_vasp_directory(calc_dir)
                if data_point:
                    data_point.update(res)
                    all_data.append(data_point)
            elif args.app == "qe":
                data_point = parse_qe_directory(calc_dir)
                if data_point:
                    data_point.update(res)
                    all_data.append(data_point)

    df = pd.DataFrame(all_data)

    if args.app == "vasp":
        feats_to_bool = ["is_hybrid", "is_spin_polarized", "has_soc", "is_ldau"]
        for feat in feats_to_bool:
            df[feat] = (df[feat]).astype(int)
        # Use numeric labels for regression modelling.
        df.loc[df["algo"] == "NORMAL", "algo"] = 1
        df.loc[df["algo"] == "FAST", "algo"] = 2
        df.loc[df["algo"] == "VERYFAST", "algo"] = 3
        df.loc[df["algo"] == "ALL", "algo"] = 4
        df.loc[df["algo"] == "DAMPED", "algo"] = 5
        df.loc[df["algo"] == "EXACT", "algo"] = 6
        df.loc[df["algo"] == "SUBROT", "algo"] = 7
        df.loc[df["algo"] == "EIGENVAL", "algo"] = 8
        df.loc[df["algo"] == "NONE", "algo"] = 9
        df.to_csv("vasp_training_data.csv", mode="a+", index=False)

    elif args.app == "qe":
        if not df.empty:
            feats_to_bool = ["is_hybrid", "is_spin_polarized", "has_soc"]
            for feat in feats_to_bool:
                if feat in df.columns:
                    df[feat] = (df[feat]).astype(int)
            df.to_csv("qe_training_data.csv", index=False)
        else:
            logging.warning("No QE data points were successfully ingested.")

    return
