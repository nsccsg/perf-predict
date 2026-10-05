# PerfPredict: Quantum ESPRESSO

Two modes of execution are developed to aid with resource recommendation for Quantum ESPRESSO (QE).
- [Heuristics-based recommender](#heu)
- [ML-based scaling prediction](#reg)

# Heuristics-based recommender <a name="heu"></a>

Based on internal benchmarking efforts, heuristics have been established for various QE calculation types. The recommender provides suggestions on the optimal amount of compute resource that provides good runtime performance while maintaining a satisfactory parallel efficiency.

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
>Using **GPUs for QE**, the expected benefits include:
>- **Faster time-to-solution:** 
>    - Performance of **1 A100 card is equivalent to 2 - 2.5 CPU nodes** on ASPIRE 2A. 
>    - Faster time-to-solution translates to **cost savings** and also **energy efficient computing**.

### Sample usage and output
```bash
$ python scripts/run_perfpredict.py --mode quick --app qe --input /path/to/inputs

 -------- Dataset size --------
   - # k-points: 8
   - # atoms: 64
   - # electrons: 450
   - ecutwfc: 80.0
******************************************************************

>>> Resource recommendations:
   - CPU Recommendation: 7 CPU node(s).
   - GPU Recommendation: 6 A100 card(s).

******************************************************************

-----------------------------------

Suggested PBS job script for CPU nodes:
===================================
#!/bin/bash
#PBS -N qe
#PBS -P <projectID>
#PBS -l select=4:ncpus=128:mpiprocs=128:ompthreads=1:mem=440GB
#PBS -l walltime=12:00:00
#PBS -j oe
cd $PBS_O_WORKDIR
export OMP_NUM_THREADS=1
module load ... # load appropriate modules here
mpirun -np 512 --cpu-bind depth -d $OMP_NUM_THREADS pw.x < input.in

-----------------------------------

Suggested PBS job script for GPU nodes:
===================================
#!/bin/bash
#PBS -N qe
#PBS -P <projectID>
#PBS -l select=1:ngpus=2:mpiprocs=2:ompthreads=16
#PBS -l walltime=12:00:00
#PBS -j oe
cd $PBS_O_WORKDIR
export OMP_NUM_THREADS=16
module load ... # load appropriate modules here
mpirun -np 2 --cpu-bind depth -d $OMP_NUM_THREADS pw.x < input.in
```

# ML-based scaling prediction <a name="reg"></a>

A machine learning model is developed using datasets of completed QE calculations to predict the wall time per electronic step. This allows for a more detailed analysis of parallel efficiency.

### Features used for training
The model uses the following features to perform predictions:
- `N_at`: Number of atoms
- `N_e`: Number of electrons
- `N_k`: Number of k-points (calculated via irreducible BZ sampling)
- `N_g`: Number of G-vectors (estimated from `ecutwfc` and cell volume)
- `npools`: Number of k-point pools
- `nproc`: Number of processors

### Parallel Efficiency Analysis
In `model` mode, PerfPredict predicts the scaling behavior across a range of processor counts (e.g., 128 to 4096 CPUs, or 1 to 16 GPUs). 

A parallel efficiency curve is generated in ASCII and `.png` format to aid the user in selecting the preferred amount of compute resources.

### Sample usage and output
```bash
python scripts/run_perfpredict.py --mode model --app qe --input /path/to/inputs

--- Parallel efficiency table ---

 nproc Predicted_Wall_Time Efficiency
   128              45.20     100.0%
   256              20.10    111.4%
   512              12.50     98.0%
   1024             8.10     78.5%
   ...

---------------------------------

Eff %  | Parallel efficiency chart
--------------------------------------------------------------------------------
 100.0 | ......................................................................
  90.0 | .****O**..............................................................
  80.0 | ...........O.......**........***....**................................
  70.0 | .....................**.****O.........**..............................
  ...

-------- Dataset size --------
   - # k-points in IBZ: 8
   - # atoms: 64
   - # electrons: 450

>>> Resource recommendation to achieve >80% parallel efficiency:
    Predicted optimal CPUs: 512
    Predicted parallel efficiency: 98.0%

-----------------------------------
```

# Input Parsing Details

PerfPredict parses the following from the QE input file:
- **Namelists**: `&control` and `&system` are scanned for parameters like `ecutwfc`.
- **Blocks**: `K_POINTS`, `ATOMIC_POSITIONS`, and `CELL_PARAMETERS` are used to determine the system size and reciprocal space sampling.
- **Electron Counting**: If `nelec` is not explicitly provided in the input file, PerfPredict automaticallly:
    1. Extracts the `pseudo_dir` from the `&control` namelist.
    2. Reads the `ATOMIC_SPECIES` block.
    3. Locates the corresponding UPF (Unified Plane-Wave) pseudopotential files in `pseudo_dir`.
    4. Sums the `z_valence` (valence electrons) from these files to calculate the total number of electrons.

**Requirement**: For this feature to work, the pseudopotential files must be accessible to the tool at the path specified in `pseudo_dir`.
