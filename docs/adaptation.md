# Adaptation Guide

PerfPredict is designed to be portable across different High Performance Computing (HPC) sites and extensible to new scientific applications. This guide walks you through the process of adapting PerfPredict to a new site or adding support for a new application.

---

## Part 1: Adding a New Application

Adding support for a new application (e.g., GROMACS, CP2K) requires implementing a predictor class and registering it within the PerfPredict pipeline.

### Step 1: Implement the Predictor Class
Create a new module in `perfpredict/apps/` (e.g., `perfpredict/apps/myapp.py`) that inherits from `BasePredict`.

**Requirements:**
- **Parsing Logic**: Implement the constructor or helper methods to parse the application's input files and store key parameters (e.g., number of atoms, k-points, energy cutoffs) as internal state.
- **Feature Extraction**: Implement `get_feats()`. This method must return a dictionary of numeric/categorical features used as inputs for the ML regression models.
- **Prediction Logic**: Implement `predict()`. This should handle:
    - `quick` mode: Use a heuristic-based approach to return a recommended number of nodes/cores.
    - `model` mode: Call the ML model inference (via `perfpredict.model.predict`) to estimate resources.
- **Command Generation**: Implement `get_cmd()` to return the correct MPI/GPU execution string (e.g., `mpirun -np {n} myapp.x`).

### Step 2: Registration and Integration
Once the predictor is implemented, integrate it into the system:

1. **CLI & API Registration**: Add the new application class to the application mapping in `perfpredict/cli/main.py` and `perfpredict/agent/api.py`.
2. **Prediction Wrapper**: Implement a corresponding prediction function (e.g., `predict_myapp(args, pred)`) in `perfpredict/model/predict.py` to handle the specific workflow of the application.

### Step 3: Model Generation & Heuristics
To enable `model` and `quick` modes:
- **Train ML Model**: Use the training pipeline to generate `.skops` model files:
  ```bash
  python scripts/run_train.py --app myapp
  ```
- **Define Heuristics**: Add application-specific heuristic parameters to `perfpredict/utils/heuristics.py` to support the `quick` mode recommendations.

---

## Part 2: Site Adaptation (Porting to New Hardware)

Porting PerfPredict to a new cluster involves modifying machine profiles, job script templates, and application heuristics.

### Step 1: Machine Profile Configuration

The core hardware specifications are managed in `perfpredict/utils/machine.py`.

#### Updating Machine Profiles
The `MachineInfo` class contains a `MACHINE_PROFILES` dictionary. To add a new site, create a new entry:

```python
MACHINE_PROFILES: dict[str, dict[str, Any]] = {
    "asp2a": {
        "cards_per_node": 4,
        "cores_per_node": 128,
        "memory_per_node": 440,  # GB
        "net": "100 Gb/sec (4X EDR)",
        "cpu": "AMD EPYC 7713 64-Core Processor",
        "gpu": "NVIDIA A100-SXM4-40GB",
        "scheduler": "pbs",
        "default_queue": "normal",
        "mpi_launcher": "mpirun",
        "gpu_omp_threads": 16,  # OpenMP threads per GPU rank in GPU jobs
        "memory_per_core": 4,  # GB/core assumed for partial-node CPU requests
        "pbs_requires_mem": True,  # mem= must be given in PBS select chunks
    },
    "your_site_id": {
        "cores_per_node": 64,
        "cards_per_node": 2,
        "memory_per_node": 256,
        "net": "100 Gb/sec (4X EDR)",
        "cpu": "AMD EPYC 7713 64-Core Processor",
        "gpu": "NVIDIA A100-SXM4-40GB",
        "scheduler": "slurm",  # "pbs" or "slurm"
        "default_queue": "batch",
        "mpi_launcher": "srun",
        "gpu_omp_threads": 8,
        "memory_per_core": 4,
        "pbs_requires_mem": False,  # e.g. scheduler assigns memory automatically
    },
}
```

**IMPORTANT**: Adding a new `site_id` here is not enough. You **must** also add a corresponding `HeuristicsProfile` for your site in `perfpredict/utils/heuristics.py` within the `SITES_PROFILES` dictionary. Failure to do so will cause a `ValueError` when calling `HeuristicsManager`. A scaffold profile with placeholder thresholds (e.g. `cpu_reg_threshold=0`) will raise `NotImplementedError` until the real values are filled in.

#### Site Detection
PerfPredict identifies the current site by matching the system hostname against the `HOSTNAME_PATTERNS` registry. Add a hostname substring for your site:

```python
# In perfpredict/utils/machine.py
HOSTNAME_PATTERNS: dict[str, str] = {
    "asp2a": "asp2a",
    "asp2b": "asp2b",
    "your-site-hostname": "your_site_id",  # substring match on the hostname
}
```

Detection only activates once a profile exists in `MACHINE_PROFILES` for the match. Resolution precedence is:

1. Explicit `--machine` flag (pinned process-wide via `MachineInfo.set_override()`); unknown names raise, so typos fail loud.
2. Hostname pattern detection.
3. `DEFAULT_MACHINE` (currently `asp2a`), with a warning.

---

### Step 2: Job Script Generation

Resource requests are formulated in `perfpredict/utils/pbs.py`.

#### Per-site settings from the machine profile
Before editing `pbs.py`, check whether the machine profile already covers your site: `PbsScriptGenerator` reads `gpu_omp_threads` (OMP threads per GPU rank), `memory_per_core` (memory estimate for partial-node CPU requests), and `pbs_requires_mem` (whether `mem=` must be written into the `select` chunk, or is assigned by the scheduler) from the active profile. Sites like ASPIRE 2B, where the scheduler assigns memory automatically, need only a profile entry — no code change here.

#### Adapting Resource Request Strings
If your site uses a different scheduler or a different PBS syntax, modify the `PbsScriptGenerator` class. 

For example, if you need to change the `#PBS -l select` format:
```python
# Example modification for a different PBS format
# From: select={nodes}:ncpus={cores}:mpiprocs={cores}:ompthreads=1:mem={mem}GB
# To: select={nodes}:ncpus={cores}:mem={mem}GB
```

**Custom Schedulers**: If the target site uses a scheduler other than PBS or Slurm, you should implement a new generator class following the pattern of `PbsScriptGenerator` and update the factory logic to instantiate the correct generator based on the `machine_profile`.

---

### Step 3: Calibrating Application Heuristics

The "Quick" mode recommendations are based on hardcoded heuristics in the application modules.

#### Location of Heuristics
Heuristics are centralized in the `HeuristicsManager` and `HeuristicsProfile` classes located in `perfpredict/utils/heuristics.py`.

#### Benchmarking for New Heuristics
To set accurate recommendations, perform a set of benchmark runs on your local site:
1. Run a series of calculations with varying system sizes (atoms $\times$ k-points).
2. Identify the point where parallel efficiency drops below 80%.
3. Calculate the ratio: $\text{Resource} / (\text{Atoms} \times \text{k-points})$.

Update the `HeuristicsProfile` for your site in `perfpredict/utils/heuristics.py` by modifying constants such as:
- `cpu_reg_threshold`: Atom count threshold for regular DFT CPU nodes.
- `cpu_hybrid_threshold`: Atom count threshold for hybrid DFT CPU nodes.
- `gpu_reg_threshold`: Atom count threshold for regular DFT GPU cards.
- `gpu_hybrid_threshold`: Atom count threshold for hybrid DFT GPU cards.
- `cpu_min_atoms` / `gpu_min_atoms`: Below these sizes, a warning is shown that the system may not use the resource efficiently.
- `cpu_small_reg_mult` / `cpu_small_hybrid_mult`: Multipliers for small systems.
- `soc_scale`: Multiplier for SOC calculations.
- `gpu_type`: GPU label used in recommendation output (e.g. `A100` for `asp2a`, `H200` for `asp2b`).

---

### Step 4: Configuring ML Scaling Analysis

The ML-based efficiency analysis in `perfpredict/model/predict.py` is tied to the node architecture of the site.

#### Update Scan Ranges and Baselines
The `proc_range` determines which processor counts are predicted. This should be aligned with your site's node size.

```python
# In perfpredict/model/predict.py
# If your node size is 64 cores instead of 128:
cpu_range = range(64, 4097, 64)
```

Additionally, update the **efficiency baseline**:
- **CPU**: Set the baseline to 1 full node (e.g., 64 CPUs).
- **GPU**: Set the baseline to 1 GPU card.

#### Efficiency Threshold
The "optimal" recommendation is currently based on a $\ge 80\%$ efficiency threshold. This can be adjusted if your hardware exhibits different scaling characteristics.

---

### Step 5: Training Site-Specific Models

For the most accurate results in `model` mode, you should train the regression models on your own site's timing data.

#### Data Collection
Use the `data_ingestion` utility to parse your completed job metadata into a CSV:
```bash
python scripts/run_dataingestion.py --app vasp --input /path/to/job/metadata
```

#### Training the Model
Run the training pipeline to generate new `.skops` model files:
```bash
python scripts/run_train.py --app vasp
```

The resulting models will be stored in the current working directory and will be used by `predict.py` for future recommendations.
