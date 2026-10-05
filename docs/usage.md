# Usage
Based on the input, `perf-predict` provides a recommendation of the resources to be used, and a sample job script that the user can adapt according to their specific configurations.

Navigate to the pages below for usage instructions for various applications.
- [VASP](apps/vasp.md)
- [Quantum ESPRESSO](apps/qe.md)

# Selecting the target machine
PerfPredict ships with site profiles for NSCC Singapore's systems:

| `--machine` value | System | GPUs |
|---|---|---|
| `asp2a` | ASPIRE 2A | NVIDIA A100 |
| `asp2b` | ASPIRE 2B | NVIDIA H200 |

The machine profile determines the node hardware used in recommendations (cores/cards per node, memory, GPU type), the heuristic thresholds, and the generated PBS job scripts.

- When run on a cluster login node, the machine is detected automatically from the hostname.
- To target a specific machine (e.g. when running off-cluster), pass `--machine`:
  ```bash
  python scripts/run_perfpredict.py --mode quick --app vasp --input ./inputs --machine asp2b
  ```
- If no machine is detected or specified, PerfPredict falls back to ASPIRE 2A (`asp2a`) with a warning. Unknown `--machine` names raise an error.

# Automatic generation of PBS job scripts
PerfPredict will automatically generate PBS job scripts for CPU execution and GPU execution. GPU job scripts will only be generated if the job is deemed to run efficiently on GPUs.

## Customisations of PBS job scripts
Further user customisation of the job scripts can be achieved using the following flags to PerfPredict:
- `-P`: Project ID
- `--env-file`: Filename of text file containing software environment customisations. See further documentation [below in this page](#env).

If the flags are not provided, PerfPredict will proceed to print the PBS job scripts to the terminal with the following warnings printed:

```
    WARNING: Environment set-up file was not specified. The modules loaded in
    the job script will be given a generic placeholder
  
        module load ... 
  
    Add the flag --env-file /path/to/env_file to specify file that loads up the
    appropriate software environment.
  
  
    WARNING: Project ID was not specified. The project ID field will
    be given a generic placeholder
    
        #PBS -P <projectID> 
  
    Add the flag -P projectID to specify a projectID.
```

### Environment file <a name="env"></a>
The text file specified using `--env-file` generally should contain modules to be loaded, environment flags to be specified, and any other commands to be run.

A sample file looks like the following:
```bash
# env.txt
module swap PrgEnv-cray PrgEnv-intel
module swap craype-x86-rome craype-x86-milan
module load mkl/2024.0
module load cray-hdf5-parallel
module rm cray-libsci
export PATH=/home/myvasp/bin:${PATH}
```

Upon loading this file in PerfPredict, the output PBS job script is as follows:
```bash
$ python scripts/run_perfpredict.py --mode quick --app vasp --input /input/dir --env-file env.txt

... [output truncated]

#!/bin/bash
#PBS -N vasp
#PBS -P <projectID>
#PBS -l select=4:ncpus=128:mpiprocs=128:ompthreads=1:mem=440GB
#PBS -l walltime=12:00:00
#PBS -j oe
cd $PBS_O_WORKDIR
export OMP_NUM_THREADS=1
module swap PrgEnv-cray PrgEnv-intel
module swap craype-x86-rome craype-x86-milan
module load mkl/2024.0
module load cray-hdf5-parallel
module rm cray-libsci
export PATH=/home/myvasp/bin:${PATH}
  
mpirun -np 512 --cpu-bind depth -d $OMP_NUM_THREADS vasp_std

... [output truncated]
```
### Further customisations
- For further customisations, `perfpredict/utils/pbs.py` can be modified directly.
- The usage of Cray MPICH is assumed when printing the PBS job scripts.
## Printing PBS job scripts to file
To print the PBS job scripts to files, add the following flag to PerfPredict:

- `--print-job-script`

This will print out the respective job scripts as files `perfpredict_cpu.pbs` and `perfpredict_gpu.pbs` (if GPUs are recommended to be used).