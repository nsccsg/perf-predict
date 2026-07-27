from perfpredict.utils.machine import MachineInfo


class PbsScriptGenerator:
    """
    A class to generate PBS (Portable Batch System) job submission scripts.
    """

    def __init__(
        self,
        job_name: str = "my_pbs_job",
        cards: int = None,
        nodes: int = None,
        cores: int = None,
        cmd_cpu: str = None,
        cmd_gpu: str = None,
        project_id: str = "<projectID>",
        env_file: str = None,
    ):
        """
        Initializes the PbsScriptGenerator with job parameters.

        Args:
            job_name (str): The name of the job.
            nodes (int): The number of nodes to request.
            cores (int): The number of processors (cores) per node.
            cmd (str): The command or script to execute.
            cmd_cpu (str): mpirun command for CPU runs.
            cmd_gpu (str): mpirun command for GPU runs.
            project_id (str): Project ID for input into job script.
            env_file (str): Filename containing environment set-up information.
        """
        self.job_name = job_name
        self.cmd_cpu = cmd_cpu
        self.cmd_gpu = cmd_gpu
        self.project_id = project_id
        self.env_file = env_file

        mach = MachineInfo()
        res = mach.get_resources()

        if cards is not None:
            if cards > res["cards_per_node"]:
                if cards % res["cards_per_node"] == 0:
                    self.gpu_nodes = cards // res["cards_per_node"]
                    self.ngpus = res["cards_per_node"]
                else:
                    self.gpu_nodes = (cards // res["cards_per_node"]) + 1
                    self.ngpus = (cards % res["cards_per_node"]) + 1
            else:
                self.gpu_nodes = 1
                self.ngpus = cards
        if nodes is not None:
            self.nodes = int(nodes)
            self.cores = res["cores_per_node"]
            self.mem = res["memory_per_node"]
        elif cores is not None:
            if cores // res["cores_per_node"] == 0:
                self.nodes = 1
            else:
                self.nodes = int(cores) // res["cores_per_node"]
            self.cores = min(int(cores), res["cores_per_node"])
            self.mem = min(int(4 * cores), res["memory_per_node"])
        else:
            self.nodes = 1
            self.cores = 1

        if self.env_file is not None:
            with open(self.env_file, "r") as f:
                self.env_str = f.read()
        else:
            self.env_str = "module load ..."
            print("""
    \033[33mWARNING:\033[0m Environment set-up file was not specified. The modules loaded in
    the job script will be given a generic placeholder

        module load ... 

    Add the flag --env-file /path/to/env_file to specify file that loads up the
    appropriate software environment.

    An example environment file can be found in tutorial/vasp/1_grir443/env.txt
                  
                  """)

        if self.project_id == "<projectID>":
            print("""
    \033[33mWARNING:\033[0m Project ID was not specified. The project ID field will
    be given a generic placeholder
                  
        #PBS -P <projectID> 

    Add the flag -P projectID to specify a projectID.

                  """)

    def generate_script(self):
        """
        Generates the full PBS script content as a string.
        """

        cpu_script, gpu_script = None, None

        if self.cmd_cpu is not None:
            cpu_script = [
                "#!/bin/bash",
                f"#PBS -N {self.job_name}",
                f"#PBS -P {self.project_id}",
                f"#PBS -l select={int(self.nodes)}:ncpus={int(self.cores)}:mpiprocs={int(self.cores)}:ompthreads=1:mem={int(self.mem)}GB",
                "#PBS -l walltime=12:00:00",
                "#PBS -j oe",
                "cd $PBS_O_WORKDIR",
                "export OMP_NUM_THREADS=1",
                self.env_str,
                self.cmd_cpu,
            ]
            print("\n-----------------------------------\n")
            print("Suggested PBS job script for CPU nodes:")
            print("===================================")
            print("\n".join(cpu_script))

        if self.cmd_gpu is not None:
            gpu_script = [
                "#!/bin/bash",
                f"#PBS -N {self.job_name}",
                f"#PBS -P {self.project_id}",
                f"#PBS -l select={int(self.gpu_nodes)}:ngpus={int(self.ngpus)}:mpiprocs={int(self.ngpus)}:ompthreads=16",
                "#PBS -l walltime=12:00:00",
                "#PBS -j oe",
                "cd $PBS_O_WORKDIR",
                "export OMP_NUM_THREADS=16",
                self.env_str,
                self.cmd_gpu,
            ]

            print("\n-----------------------------------\n")
            print("Suggested PBS job script for GPU nodes:")
            print("===================================")
            print("\n".join(gpu_script))

        return cpu_script, gpu_script
