from perfpredict.utils.parser import parse_args
from perfpredict.apps.vasp import VASPPredict
from perfpredict.utils.pbs import PbsScriptGenerator
from perfpredict.model.predict import predict_vasp


def main():
    args = parse_args()

    if args.mode != "quick" and args.mode != "model":
        raise Exception("Invalid input for --mode. Valid options: 'quick' or 'model'.")

    if args.app == "vasp":
        pred = VASPPredict(input_dir=args.input_dir)

    if args.mode == "quick":
        gpu_cards, cpu_nodes, cpu_cores = pred.predict_resources()
    elif args.mode == "model":
        if args.app == "vasp":
            # for now no GPU prediction.
            gpu_cards, cpu_nodes = None, None
            cpu_cores, gpu_cards = predict_vasp(
                args, pred
            )  # to generalise predict process.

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
        if cpu_script is not None:
            with open("perfpredict_cpu.pbs", "w") as f:
                for line in cpu_script:
                    f.write(line + "\n")

        if gpu_script is not None:
            with open("perfpredict_gpu.pbs", "w") as f:
                for line in gpu_script:
                    f.write(line + "\n")
