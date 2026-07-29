# Site Adaptation Guide

PerfPredict is designed to be portable across different High Performance Computing (HPC) sites. While it is currently developed for NSCC Singapore's ASPIRE 2A system, it can be adapted to other clusters by modifying machine profiles, job script templates, and application heuristics.

This guide walks you through the necessary steps to port PerfPredict to a new site.

## Step 1: Machine Profile Configuration

The core hardware specifications are managed in `perfpredict/utils/machine.py`.

### Updating Machine Profiles
The `MachineInfo` class contains a `MACHINE_PROFILES` dictionary. To add a new site, create a new entry in this dictionary:

```python
MACHINE_PROFILES: dict[str, dict[str, Any]] = {
    "asp2a": {
        "cards_per_node": 4,
        "cores_per_node": 128,
        "memory_per_node": 440,  # GB
        "net": "100 Gb/sec (4X EDR)",  # ibstatus
        "cpu": "AMD EPYC 7713 64-Core Processor",  # lscpu
        "gpu": "NVIDIA A100-SXM4-40GB",  # nvidia-smi --query-gpu name --format=csv
        "scheduler": "pbs",
        "default_queue": "normal",
        "mpi_launcher": "mpirun",
    }
    "your_site_id": {
        "cores_per_node": 64,  # Replace with your node's CPU count
        "cards_per_node": 2,    # Replace with your node's GPU count
        "memory_per_node": 256, # Replace with your node's memory in GB
        "net": "100 Gb/sec (4X EDR)",  # Interconnects, obtained via ibstatus
        "cpu": "AMD EPYC 7713 64-Core Processor",  # CPU, obtained via lscpu
        "gpu": "NVIDIA A100-SXM4-40GB",  # GPU, obtained via nvidia-smi --query-gpu name --format=csv
        "scheduler": "slurm",  # "pbs" or "slurm"
        "default_queue": "batch",
        "mpi_launcher": "srun",
    },
}
```

### Site Detection
PerfPredict identifies the current site by checking the system hostname. Update the `MachineInfo` logic to recognize your site:

```python
# In perfpredict/utils/machine.py
hostname = socket.gethostname()
if "your-site-hostname" in hostname:
    self.site_id = "your_site_id"
else:
    self.site_id = "asp2a" # Default
```

---

## Step 2: Job Script Generation

Resource requests are formulated in `perfpredict/utils/pbs.py`.

### Adapting Resource Request Strings
If your site uses a different scheduler (e.g., Slurm) or a different PBS syntax, you must modify the `PbsScriptGenerator` class. 

For example, if you need to change the `#PBS -l select` format to match your site's required flags:

```python
# Example modification for a different PBS format
# From: select={nodes}:ncpus={cores}:mpiprocs={cores}:ompthreads=1:mem={mem}GB
# To: select={nodes}:ncpus={cores}:mem={mem}GB
```

If you are porting to Slurm, you will need to replace the `#PBS` flags with `#SBATCH` flags and update the `generate_script` method to use Slurm's resource specification logic.

---

## Step 3: Calibrating Application Heuristics

The "Quick" mode recommendations are based on hardcoded heuristics in the application modules.

### Location of Heuristics
- **VASP**: `perfpredict/apps/vasp.py`
- **Quantum ESPRESSO**: `perfpredict/apps/qe.py`

### Benchmarking for New Heuristics
To set accurate recommendations, perform a set of benchmark runs on your local site:
1. Run a series of calculations with varying system sizes (atoms $\times$ k-points).
2. Identify the point where parallel efficiency drops below 80%.
3. Calculate the ratio: $\text{Resource} / (\text{Atoms} \times \text{k-points})$.

Update the constants in the `_predict_general` method of the respective app class:

```python
# Example: Updating VASP CPU heuristics
# Regular DFT: 1 node per 100 atoms per k-point
recommendation = (atoms * kpoints) / 100 
```

Replace the `100` with your benchmarked value.

---

## Step 4: Configuring ML Scaling Analysis

The ML-based efficiency analysis in `perfpredict/model/predict.py` is tied to the node architecture of the site.

### Update Scan Ranges and Baselines
The `proc_range` determines which processor counts are predicted. This should be aligned with your site's node size.

```python
# In perfpredict/model/predict.py
# If your node size is 64 cores instead of 128:
cpu_range = range(64, 4097, 64) 
```

Additionally, update the **efficiency baseline**:
- **CPU**: Set the baseline to 1 full node (e.g., 64 CPUs).
- **GPU**: Set the baseline to 1 GPU card.

### Efficiency Threshold
The "optimal" recommendation is currently based on a $\ge 80\%$ efficiency threshold. This can be adjusted if your hardware exhibits different scaling characteristics.

---

## Step 5: Training Site-Specific Models

For the most accurate results in `model` mode, you should train the regression models on your own site's timing data.

### Data Collection
Use the `data_ingestion` utility to parse your completed job metadata into a CSV:
```bash
python scripts/run_dataingestion.py --app vasp --input /path/to/job/metadata
```

### Training the Model
Run the training pipeline to generate new `.skops` model files:
```bash
python scripts/run_train.py --app vasp
```

The resulting models will be stored in the current working directory and will be used by `predict.py` for future recommendations.
