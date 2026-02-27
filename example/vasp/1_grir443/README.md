# Tutorial for VASP: GRIR443
This dataset is adapted from the [grir443 benchmark data set from Quantum ESPRESSO](https://repository.prace-ri.eu/git/UEABS/ueabs/-/tree/master/quantum_espresso/test_cases/medium?ref_type=heads).

For demonstration purposes, the POTCAR is truncated to contain only the fields that are parsed by PerfPredict.

- [Heuristics-based predictions](#heuristics-based-predictions)
- [Regression model predictions](#regression-model-predictions)
- [Strong scaling analysis](#strong-scaling-analysis)

# Heuristics-based predictions
## 1. Basic run
```
# using pip-based installation
python ../../../scripts/run_perfpredict.py --mode quick --app vasp --input-dir .

# using uv-based installation
uv run ../../../scripts/run_perfpredict.py --mode quick --app vasp --input-dir .
```
You will get a prediction as per below:
```
-------- Dataset size --------
   - # k-points in IBZ: 4
   - # atoms: 443
   - # electrons: 2987
WARNING: NSIM is not set in INCAR. It is recommended to set NSIM
         to achieve faster time-to-solution, especially for GPU runs.

******************************************************************

>>> Resource recommendations:
   - CPU Recommendation: 16 CPU node(s).
     (Heuristic: 1 node per 100 atoms, per k-point for regular DFT)
   - GPU Recommendation: 8 A100 card(s).
     (Heuristic: 1 A100 card per 200 atoms, per k-point for regular DFT)

******************************************************************
```

## 2. PBS job script generation
Note the warnings generated from step 1:
```
    WARNING: Environment set-up file was not specified. The modules loaded in
    the job script will be given a generic placeholder

        module load ... 

    Add the flag --env-file /path/to/env_file to specify file that loads up the
    appropriate software environment.

    An example environment file can be found in tutorial/vasp/1_grir443/env.txt
                  
                  

    WARNING: Project ID was not specified. The project ID field will
    be given a generic placeholder
                  
        #PBS -P <projectID> 

    Add the flag -P projectID to specify a projectID.
```
Have a look at `env.txt`, which contains some generic modules that will be added to the generated PBS job script when used in conjunction with flag `--env-file env.txt`.

Now generate a PBS job script with the following. The flag `--print-job-script` outputs the PBS job scripts to files `perfpredict_cpu.pbs` and `perfpredict_gpu.pbs` respectively.
```
# using pip-based installation
python ../../../scripts/run_perfpredict.py --mode quick --app vasp --input-dir . --env-file env.txt -P MyProject --print-job-script

# using uv-based installation
uv run ../../../scripts/run_perfpredict.py --mode quick --app vasp --input-dir . --env-file env.txt -P MyProject --print-job-script
```

Generated PBS job scripts as below:
```
-----------------------------------

Suggested PBS job script for CPU nodes:
===================================
#!/bin/bash
#PBS -N vasp
#PBS -P MyProject
#PBS -l select=16:ncpus=128:mpiprocs=128:ompthreads=1:mem=440GB
#PBS -l walltime=12:00:00
#PBS -j oe
cd $PBS_O_WORKDIR
export OMP_NUM_THREADS=1
module swap PrgEnv-cray PrgEnv-intel
module swap craype-x86-rome craype-x86-milan
module load mkl/2024.0
module load cray-hdf5-parallel

mpirun -np 2048 --cpu-bind depth -d $OMP_NUM_THREADS vasp_std

-----------------------------------

Suggested PBS job script for GPU nodes:
===================================
#!/bin/bash
#PBS -N vasp
#PBS -P MyProject
#PBS -l select=2:ngpus=4:mpiprocs=4:ompthreads=16
#PBS -l walltime=12:00:00
#PBS -j oe
cd $PBS_O_WORKDIR
export OMP_NUM_THREADS=16
module swap PrgEnv-cray PrgEnv-intel
module swap craype-x86-rome craype-x86-milan
module load mkl/2024.0
module load cray-hdf5-parallel

mpirun -np 8 --cpu-bind depth -d $OMP_NUM_THREADS vasp_std
```

# Regression model predictions
```
# using pip-based installation
python ../../../scripts/run_perfpredict.py --mode model --app vasp --input-dir .

# using uv-based installation
uv run ../../../scripts/run_perfpredict.py --mode model --app vasp --input-dir .
```
To obtain the regression models, please visit the [documentation on regression model distribution](../../../docs/model_huggingface.md) to find out more information.

Using the number of CPU cores or number of GPU cards as the input parameters, the predicted wall time per electronic step will be used to compute the parallel efficiency of the dataset.

The parallel efficiency graph is output in ASCII format to the terminal, and also in `.png` format to a file.

![alt text](assets/ascii.png)

![Parallel Efficiency Scaling](assets/parallel_efficiency_chart_CPU.png)

Based on this information, we can decide on what is the optimal amount of compute resources needed to have an optimal balance between time-to-solution (influenced by walltime) and cost (influenced by parallel efficiency).

A helpful rule-of-thumb is to use the amount compute resources where the parallel efficiency is around 80%, which in the case of the above example is printed in the terminal as:
```
******************************************************************

>>> Resource recommendation to acheive >80% parallel efficiency:
    Predicted optimal CPUs: 1024
    Predicted parallel efficiency: 87.5%

******************************************************************
```
The predictions here are highly dependent on the diversity of trained data. In particular, due to the inherent weakness in extrapolation, the predicted values here may not be satisfactory.

# Strong scaling analysis
To test out whether the predicted resource recommendations make sense, the best way is to do a strong scaling analysis. Scripts are provided together with PerfPredict (for example, [running VASP on ASPIRE 2A](../../../scripts/scaling_tests_aspire2a/vasp)) to make the process of strong scaling analysis easier to do.

## 1. Prepare input set and directories
To perform strong scaling, it is not necessary to perform a fully converged calculation. We can run the calculation for say ten electronic steps, which is sufficient to give an idea of the scaling when trying to run a full calculation inclusive of ionic relaxation. Inspect the `INCAR` to have an idea.

Prepare the directories by running the following command:
```bash
cp ../../../scripts/scaling_tests_aspire2a/vasp/*sh .
chmod +x prep.sh
./prep.sh -t cpu -l "1 2 4 8 16" -r 3 -P MyProject -e env.txt
# substitute "MyProject" with your project ID.
```

You may need to modify `env.txt` to set-up the software environment depending on how VASP was compiled.

Resulting directories:
```
16nodes_rep1        1nodes_rep2         2nodes_rep3         8nodes_rep1
16nodes_rep2        1nodes_rep3         4nodes_rep1         8nodes_rep2
16nodes_rep3        2nodes_rep1         4nodes_rep2         8nodes_rep3
1nodes_rep1         2nodes_rep2         4nodes_rep3         
```

Run these jobs in a cluster. The most efficient way is to write a bash script to submit all the jobs with one single command.

## 2. Analyse the results
After all the jobs are successfully completed, analyse the results:

```bash
chmod +x analyse.sh
./analyse.sh -t cpu -l "1 2 4 8 16" -r 3
```

Get sample results as following. To achieve 80% parallel efficiency for instance, one can opt to use xx CPU nodes.

`TODO sample results`

A similar analysis can be performed for GPU calculations, by replacing `-t cpu` with `-t gpu`, and modifying the input `-l` to some sensible values, say `-l "1 2 4 8"`.