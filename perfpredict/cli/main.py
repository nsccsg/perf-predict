from perfpredict.utils.parser import parse_args
from perfpredict.apps.vasp import VASPPredict
from perfpredict.apps.qe import QEPredict
from perfpredict.apps.gromacs import GromacsPredict
from perfpredict.utils.machine import MachineInfo
from perfpredict.utils.pbs import PbsScriptGenerator
from perfpredict.utils.heuristics import apply_performance_profile

PREDICTOR_MAP = {
    "vasp": VASPPredict,
    "qe": QEPredict,
    "gromacs": GromacsPredict,
}


def main():
    args = parse_args()

    if args.machine:
        # Validate up front, then pin the profile process-wide so the
        # MachineInfo() constructions deeper in the call stack use it.
        MachineInfo.set_override(args.machine)

    if args.mode not in ["quick", "model"]:
        raise ValueError("Invalid input for --mode. Valid options: 'quick' or 'model'.")

    predictor_cls = PREDICTOR_MAP.get(args.app)
    if not predictor_cls:
        raise ValueError(f"Unsupported application: {args.app}")

    pred = predictor_cls(input=args.input)
    result = pred.predict(args.mode, args.debug)

    # Apps may return (gpu, nodes, cores) or (gpu, nodes, cores, walltime)
    gpu_cards, cpu_nodes, cpu_cores = result[:3]
    walltime = result[3] if len(result) > 3 else None

    if gpu_cards is None and cpu_nodes is None and cpu_cores is None:
        return

    gpu_cards, cpu_nodes, cpu_cores = apply_performance_profile(
        gpu_cards, cpu_nodes, cpu_cores, args.profile
    )

    cmd_cpu, cmd_gpu = pred.get_cmd(
        gpu_cards=gpu_cards, cpu_nodes=cpu_nodes, cpu_cores=cpu_cores
    )

    cpu_script, gpu_script = PbsScriptGenerator(
        job_name=args.app,
        cards=gpu_cards,
        nodes=cpu_nodes,
        cores=cpu_cores,
        cmd_cpu=cmd_cpu,
        cmd_gpu=cmd_gpu,
        project_id=args.project_id,
        env_file=args.env_file,
        walltime=walltime or 12,
    ).generate_script()

    if args.print_job_script:
        scripts = {
            "perfpredict_cpu.pbs": cpu_script,
            "perfpredict_gpu.pbs": gpu_script,
        }
        for filename, script in scripts.items():
            if script:
                with open(filename, "w") as f:
                    f.write("\n".join(script) + "\n")
