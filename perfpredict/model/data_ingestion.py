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

    Timing is measured over the first ionic step only: electronic-step
    times are summed until the first ``LOOP+`` block, which VASP writes
    when an ionic step completes. An OUTCAR without any ``LOOP+`` (the
    run never finished its first ionic step) therefore reports timing as
    not available, and callers must treat the job as having no usable
    timing.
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
                    if temp_e_steps > 0:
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


# Numeric labels for the ALGO feature (regression modelling).
ALGO_LABELS = {
    "NORMAL": 1,
    "FAST": 2,
    "VERYFAST": 3,
    "ALL": 4,
    "DAMPED": 5,
    "EXACT": 6,
    "SUBROT": 7,
    "EIGENVAL": 8,
    "NONE": 9,
}

# Boolean features coerced to int before CSV output.
BOOL_FEATURES = ("is_hybrid", "is_spin_polarized", "has_soc", "is_ldau")


def extract_vasp_row(calc_dir):
    """
    Extracts one training-data row from a VASP job directory.

    Returns ``(row, None)`` on success or ``(None, reason)`` on failure,
    where ``reason`` is a short human-readable string suitable for a
    deposit pipeline's failure report.
    """
    try:
        pred = VASPPredict(input=calc_dir)
        if getattr(pred, "unsupported_calc", False):
            return None, "unsupported calculation type or parsing error"
        feats = pred.get_feats()
        outcar = os.path.join(calc_dir, "OUTCAR")
        nproc, threads, nodes, loop_time, is_gpu, force_stress_time = parse_outcar(
            outcar
        )

        if loop_time is None:
            return None, "no timing info in OUTCAR"

        feats.update(
            {
                "nproc": nproc,
                "threads": threads,
                "nodes": nodes,
                "is_gpu": is_gpu,
                "loop_time": loop_time,
                "force_stress_time": force_stress_time,
            }
        )
        return feats, None

    except Exception as e:
        return None, f"parse error: {e}"


def normalize_vasp_row(row):
    """
    Coerces a raw VASP row to its stored form: booleans to ints and
    the ALGO label to its numeric code. Returns a new dict.
    """
    out = dict(row)
    for feat in BOOL_FEATURES:
        if feat in out:
            out[feat] = int(bool(out[feat]))
    if "algo" in out:
        algo = str(out["algo"]).upper()
        if algo in ALGO_LABELS:
            out["algo"] = ALGO_LABELS[algo]
    return out


def parse_vasp_directory(calc_dir):
    """Parses a single VASP directory for features and target."""
    row, reason = extract_vasp_row(calc_dir)
    if row is None:
        logging.warning(f"Could not ingest {calc_dir}: {reason}")
    return row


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
    """
    Legacy one-shot ingestion over a static tree of job directories.

    .. deprecated::
        Use the ``perfpredict-ingest`` console script (deposit pipeline in
        ``perfpredict.model.ingest_pipeline``), which validates, moves and
        deduplicates deposits. This wrapper keeps the old semantics:
        re-runnable scan of one directory level, CSV appended to the
        current working directory, no moves and no ledger.
    """
    logging.warning(
        "ingest_data() is deprecated; use the perfpredict-ingest command instead."
    )
    args = parse_args()
    mach = MachineInfo()
    res = mach.get_resources()
    base_archive_dir = args.input
    all_calc_dirs = [
        os.path.join(base_archive_dir, d) for d in os.listdir(base_archive_dir)
    ]

    all_data = []
    for calc_dir in all_calc_dirs:
        if os.path.isdir(calc_dir):
            if args.app == "vasp":
                data_point = parse_vasp_directory(calc_dir)
                if data_point:
                    all_data.append(normalize_vasp_row(data_point))
            elif args.app == "qe":
                data_point = parse_qe_directory(calc_dir)
                if data_point:
                    all_data.append(data_point)

    if not all_data:
        logging.warning(f"No {args.app} data points were successfully ingested.")
        return

    for data_point in all_data:
        data_point.update(res)
    df = pd.DataFrame(all_data)

    if args.app == "vasp":
        df.to_csv("vasp_training_data.csv", mode="a+", index=False)
    elif args.app == "qe":
        for feat in ("is_hybrid", "is_spin_polarized", "has_soc"):
            if feat in df.columns:
                df[feat] = df[feat].astype(bool).astype(int)
        df.to_csv("qe_training_data.csv", index=False)

    return
