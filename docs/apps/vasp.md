# PerfPredict: VASP
Two modes of execution are developed to aid with resource recommendation.
- [Heuristics-based recommender](#heu)
- [Regression model prediction](#reg)

To aid in analysing the strong scaling of a particular dataset, scripts are prepared to help streamline the process. Please navigate to [Strong scaling analysis](#scale) for further instructions.
# Heuristics-based recommender <a name="heu"></a>
Based on internal benchmarking efforts, heuristics have been established for various applications. Based on the size of the dataset, the recommender provides suggestions on the optimal amount of compute resource that provides good runtime performance while maintaining a satisfactory parallel efficiency.

Based on our benchmarks, we provide some “rules-of-thumb” below to estimate the compute resources to be requested corresponding to the problem size.

>- **ASPIRE 2A CPU**
>    - **Regular DFT**: Every 100 atoms ~ 1 CPU node per k-point
>    - **Hybrid DFT**: Every 100 atoms ~ 4 CPU node per k-point
>- **ASPIRE 2A GPU**
>	- **Regular DFT**: Every 200 atoms ~ 1 A100 card per k-point
>    - **Hybrid DFT**: Every 100 atoms ~ 4 A100 cards per k-point
>- **ASPIRE 2B CPU / GPU (H200)**
>    - The same thresholds currently apply: 2B heuristics follow the 2A benchmarks, pending 2B-specific tuning.
>    - On ASPIRE 2B (detected from the hostname, or selected with `--machine asp2b`), recommendations refer to H200 cards automatically.
>
>Using **GPUs for VASP**, the expected benefits include:
>- **Faster time-to-solution:** 
>    - Performance of **1 A100 card is equivalent to 2 - 2.5 CPU nodes** on ASPIRE 2A. 
>    - Faster time-to-solution translates to **cost savings** and also **energy efficient computing**.

Sample usage for VASP and output given below. 
```
$ python scripts/run_perfpredict.py --mode quick --app vasp --input ./dir/to/input/files

 -------- Dataset size --------

   - # k-points in IBZ: 5
   - # atoms: 324
   - # electrons: 1914
WARNING: NSIM is not set in INCAR. It is recommended to set NSIM
         to achieve faster time-to-solution, especially for GPU runs.

-> General resource recommendation based on NSCC internal benchmarking:
   - CPU Recommendation: 15 CPU node(s).
     (Heuristic: 1 node per 100 atoms, per k-point for regular DFT)
   - GPU Recommendation: 4 A100 card(s).
     (Heuristic: 1 A100 card per 200 atoms, per k-point for regular DFT)
   

-----------------------------------

Suggested PBS job script for CPU nodes:
===================================
#!/bin/bash
#PBS -N vasp
#PBS -P <projectID>
#PBS -l select=15:ncpus=128:mpiprocs=128:ompthreads=1:mem=440GB
#PBS -l walltime=12:00:00
#PBS -j oe
cd $PBS_O_WORKDIR
export OMP_NUM_THREADS=1
module load ... # load appropriate modules here

mpirun -np 1920 --cpu-bind depth -d $OMP_NUM_THREADS vasp_std

-----------------------------------

Suggested PBS job script for GPU nodes:
===================================
#!/bin/bash
#PBS -N vasp
#PBS -P <projectID>
#PBS -l select=1:ngpus=4:mpiprocs=4:ompthreads=16
#PBS -l walltime=12:00:00
#PBS -j oe
cd $PBS_O_WORKDIR
export OMP_NUM_THREADS=16
module load ... # load appropriate modules here

mpirun -np 4 --cpu-bind depth -d $OMP_NUM_THREADS vasp_std
```
# Regression model prediction <a name="reg"></a>
A regression model is developed with initial datasets which aims to achieve the same objective as the heuristics-based recommender described above. As the current data set is small, a random forest regressor is employed to perform the predictions.

The following features are used to train the model, with the dataset split into 80% for training and 20% for testing:
- `N_at`: Number of atoms -> includes effects of number of PAW projectors
- `N_e`: Number of electrons -> includes effects of number of bands
- `N_k`: Number of k-points -> includes effects of reciprocal space sampling
- `N_g`: Number of g-vectors -> includes effects of cell size, ENCUT, PREC
- `kpar`: KPAR -> includes effects of parallelisation flags
- `nproc`: Number of processors 

The number of threads is assumed to be 1. Separate models are trained for spin-polarised calculations.

Training data is collected through a deposit-based ingestion pipeline: users deposit completed VASP jobs (inputs + `OUTCAR`) into a designated drop directory under a date+content-hash name — either with the dependency-free standalone script (`scripts/deposit_vasp.py`) or, if they have PerfPredict installed, the API (`perfpredict.utils.deposit.deposit_vasp_job()`). Maintainers then run `perfpredict-ingest` to extract the features above into the training CSV. See the [contribution guide](../contributing.md) for the workflow.

Currently, `run_predict` assumes that the trained models are stored in the current working directory. Also, the predictions currently only cover CPU runs.

A parallel efficiency curve is generated in ASCII and `.png` format to aid the user in selecting the preferred amount of compute resources for their calculation.

Sample usage for VASP and output given below. 
```
python scripts/run_perfpredict.py --mode model --app vasp --input ./dir/to/input/files

--- Parallel efficiency table ---

 nproc Predicted_Wall_Time Efficiency
   128               67.72     100.0%
   256               31.72     106.7%
   384               24.80      91.0%
   512               17.71      95.6%
   640               17.08      79.3%
   768               13.45      83.9%
   896                9.98      97.0%
  1024               10.40      81.4%
  1152               10.51      71.6%
  1280                9.88      68.5%
  1408                9.76      63.1%
  1536                9.77      57.8%
  1664                9.77      53.3%
---------------------------------

  
Notes: 
 (1) the predicted wall time may be the same for consecutive
     CPU counts. This indicates that there is insufficient data for
     the regression model to capture the patterns for the particular
     CPU count.

   (2) nproc: Number of CPUs.
     Predicted_Wall_Time: Predicted wall time per electronic step in seconds.
     Efficiency: Parallel efficiency, relative to baseline (1 CPU node).

  

Eff %  | Parallel efficiency chart
--------------------------------------------------------------------------------
 120.0 | ......................................................................
 113.7 | ......................................................................
 107.4 | .****O**..............................................................
 101.1 | O-------+++-+++++O+-------------++O+----------------------------------
  94.7 | ...........O.......**........***....**................................
  88.4 | .....................**.****O.........**..............................
  82.1 | .......................O................O*****........................
  75.8 |                                               O****                   
  69.5 |                                                    O*****             
  63.2 |                                                          O*****O***** 
  56.8 |                                                                      O
  50.5 |                                                                       
  44.2 |                                                                       
  37.9 |                                                                       
  31.6 |                                                                       
  25.3 |                                                                       
  18.9 |                                                                       
  12.6 |                                                                       
   6.3 |                                                                       
   0.0 |                                                                       
--------------------------------------------------------------------------------
nproc  | 128        384         640        896         1152       1408         
  
Legend:
  O : Data point
  * : Trend line
  - : Ideal efficiency
  . : Recommended zone (> 80% Efficiency)
  + : Intersection with ideal line
  
-------- Dataset size --------
   - # k-points in IBZ: 8
   - # atoms: 108
   - # electrons: 949
  
>>> Resource recommendation to acheive >80% parallel efficiency:
    Predicted optimal CPUs: 1024
    Predicted parallel efficiency: 81.4%
  
-----------------------------------
  
Suggested PBS job script for CPU nodes:
===================================
#!/bin/bash
#PBS -N vasp
#PBS -P <projectID>
#PBS -l select=8:ncpus=128:mpiprocs=128:ompthreads=1:mem=440GB
#PBS -l walltime=12:00:00
#PBS -j oe
cd $PBS_O_WORKDIR
export OMP_NUM_THREADS=1
module load ... # load appropriate modules here
  
mpirun -np 1024 --cpu-bind depth -d $OMP_NUM_THREADS vasp_std
```
![Parallel Efficiency Scaling](assets/parallel_efficiency_chart.png)
The parallel efficiency should decrease in general when the number of processes is increased. More data is needed to refine the model for better predictions.
# Strong scaling analysis <a name="scale"></a>
To aid with analysing the strong scaling of a particular dataset, bash scripts are provided in `scripts/scaling_tests_aspire2a/vasp` to automate the process.

The aims of these scripts are as follows: 
- Validate the predictions made by `perf-predict` using both heuristics and regression model approaches
- Enable self-serviced strong scaling analysis to better understand application performance, ultimately promoting efficient utilisation of compute resources.

1. `prep.sh`:
Prepares directories that can be submitted as individual batch jobs. Supports both CPU and GPU strong scaling jobs.

2. `analyse.sh`:
Parses the OUTCAR in the directories with completed calculations to analyse the strong scaling of the dataset.

## Usage instructions
First prepare the inputs (INCAR, KPOINTS, POSCAR, POTCAR) and place them in a directory. The inputs are assumed to be valid!

Run `chmod +x` on `prep.sh` and `analyse.sh` if not done so:

```
chmod +x prep.sh analyse.sh
```

Run `prep.sh` as follows:

```
./prep.sh -P project-id -l "1 2 4 8 16" -r 3 -t testtype
```

- `-P`: Project ID assigned for your project.
- `-l`: List of CPU nodes/GPU cards to be tested.
- `-r`: Number of repeated measurements. Recommended to perform repeated measurements to obtain a reliable result.
- `-t`: Input `cpu` or `gpu`. For CPU/GPU scaling tests.

> Note: In general, for strong scaling, the requested amount of resource should increase in multiples of 2. (i.e. 1 CPU node, 2 CPU nodes, 4 CPU nodes...) However, in cases where e.g. there are three k-points in the irreducible Brillouin zone (one can find this information from IBZKPT after starting a VASP calculation), it is better to first start with 1 CPU node and 3 CPU nodes to get a baseline, then sequentially add 3 CPU nodes; (i.e. 1 CPU node, 3 CPU nodes, 6 CPU nodes, 9 CPU nodes) in this way the communication between nodes can be minimised in conjuction with setting `KPAR=3` in the INCAR.

For example, running `prep.sh` with the following parameters generates the following directories:
```
./test.sh -P project-id -l "1 2 4" -r 3 -t cpu

$ ls
1nodes_rep1  1nodes_rep3  2nodes_rep2  4nodes_rep1  4nodes_rep3  KPOINTS  POTCAR  prep.sh
1nodes_rep2  2nodes_rep1  2nodes_rep3  4nodes_rep2  INCAR        POSCAR   
```
Run all the individual jobs via the job scheduler. After all the jobs have been successfully completed, analyse the strong scaling results using `analyse.sh`
```
./analyse.sh -l "1 2 4 8 16" -r 3 -t testtype
```
The input flags are the same as that of `prep.sh`. At present, `analyse.sh` will assume that the command line inputs are consistent with what was input into `prep.sh`.

`analyse.sh` will compute the average and standard deviation for each CPU node/GPU card value to be tested. Then, the parallel efficiency is computed. The tabulated results are printed to the terminal, with sample output as follows:

```
./analyse.sh -l "1 2 4" -r 3 -t cpu

CPU nodes    | LOOP+ avg(s) | stdev        | Eff(%)     | Elap avg(s)  | stdev        | Eff(%)    
-------------------------------------------------------------------------------------------------
1            | 151.1        | 20.5         | 100.0      | 268.7        | 88.0         | 100.0     
2            | 75.1         | 6.4          | 100.6      | 196.0        | 140.8        | 68.5      
4            | 72.0         | 24.7         | 52.5       | 268.8        | 45.7         | 25.0
```