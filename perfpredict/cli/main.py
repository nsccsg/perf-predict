from perfpredict.utils.parser import parse_args
from perfpredict.apps.vasp import VASPPredict
from perfpredict.apps.qe import QEPredict
from perfpredict.apps.gromacs import GromacsPredict
from perfpredict.utils.pbs import PbsScriptGenerator

PREDICTOR_MAP = {
    "vasp": VASPPredict,
    "qe": QEPredict,
    "gromacs": GromacsPredict,
}


def main():
    args = parse_args()

    if args.mode not in ["quick", "model"]:
        raise ValueError("Invalid input for --mode. Valid options: 'quick' or 'model'.")

    predictor_cls = PREDICTOR_MAP.get(args.app)
    if not predictor_cls:
        raise ValueError(f"Unsupported application: {args.app}")

    pred = predictor_cls(input=args.input)
    gpu_cards, cpu_nodes, cpu_cores = pred.predict(args)

    if gpu_cards is None and cpu_nodes is None and cpu_cores is None:
        return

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
