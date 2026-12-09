# Contributing to PerfPredict

Thank you for your interest in contributing to PerfPredict! Whether you are adding a new application, porting to a new HPC site, or fixing a bug, this guide will help you get started.

## Architectural Overview

PerfPredict is structured as a pipeline that transforms scientific input files into resource recommendations and executable job scripts.

### Data Flow
`Input Files` $\rightarrow$ `Predictor` (Parsing) $\rightarrow$ `Model/Heuristics` (Prediction) $\rightarrow$ `Script Generator` (PBS/Slurm Script)

### Core Components
1. **Application Layer (`perfpredict/apps/`)**: 
   - Defines the `BasePredict` interface.
   - Handles parsing of application-specific input files (e.g., VASP `INCAR`, QE input files).
   - Extracts features for ML models.
2. **Model Layer (`perfpredict/model/`)**:
   - `predict.py`: Coordinates the prediction workflow, calculating parallel efficiency and finding the optimal resource allocation.
   - `train.py`: Provides pipelines for training regression models based on timing data.
3. **Utility Layer (`perfpredict/utils/`)**:
   - `machine.py`: Manages hardware profiles for different HPC sites.
   - `heuristics.py`: Centralizes the "Quick" mode logic and site-specific thresholds.
   - `pbs.py`: Generates the final job script based on recommendations.

## How to Contribute

### 1. Adding a New Application
Adding a new scientific application is a major contribution. Please refer to the [Adaptation Guide](adaptation.md#part-1-adding-a-new-application) for a detailed step-by-step technical walkthrough.

### 2. Porting to a New Site
To adapt PerfPredict to a new HPC cluster, follow the [Site Adaptation Guide](adaptation.md#part-2-site-adaptation). Key steps include updating `MACHINE_PROFILES` and calibrating `SITES_PROFILES` heuristics.

### 3. Contributing Job Metadata
Improving our ML models requires real-world timing data. If you have completed jobs, contributing is one step — you only deposit files, never generate data:

**For contributors:**
1. Grab `scripts/deposit_vasp.py` from this repo (a single dependency-free Python file — copy it anywhere and run it).
2. For each completed VASP job (folder with `INCAR`, `POSCAR`, `KPOINTS`, `POTCAR`, `OUTCAR`):
   ```bash
   python deposit_vasp.py /path/to/completed_job --to /path/to/drop-dir
   ```
   The script validates the folder and copies it into the drop directory under a `<YYYYMMDD>_<hash>` name (hash of the OUTCAR — the same job always maps to the same folder, so re-depositing just refreshes it). You are done; no CSVs or installs on your side.

   *Alternative:* if you already have `perfpredict` installed and want deposits wired into your own job-postprocessing scripts, use the API instead of the script:
   ```python
   from perfpredict.utils.deposit import deposit_vasp_job, DepositValidationError

   try:
       result = deposit_vasp_job("/scratch/jobs/si_run1", "/project/deposits")
       print("deposited at", result.path)  # e.g. /project/deposits/20261208_a3f2b1c9
   except DepositValidationError as e:
       print("incomplete job:", e.problems)
   ```

**For maintainers:**
Run the ingestion over the drop directory (safe to re-run; already-ingested and duplicate jobs are skipped):
   ```bash
   perfpredict-ingest /path/to/drop-dir --machine asp2a
   ```
Ingested jobs move to `_processed/`; rejected ones move to `_failed/` with a `.failure_reason` file (notify the depositor to fix and re-deposit).

*Drop directory permissions:* depositors only need `wx` on the drop dir (they create folders, never list or read). The deposit tool creates each deposit owner-only (`700`/`600`) regardless of the depositor's umask, so co-depositors cannot read each other's jobs.

> The previous `scripts/run_dataingestion.py` entry point is deprecated; the deposit pipeline above replaces it.

## Development Workflow

### Testing & Verification
Before submitting a Pull Request, ensure your changes are verified:
1. **Linting & Formatting**:
   ```bash
   make lint
   make fmt
   ```
2. **Test Suite**: Run the full pytest suite to ensure no regressions:
   ```bash
   make test
   ```

### Submission Process
1. Create a feature branch from `main`.
2. Implement your changes and add corresponding tests.
3. Submit a Pull Request with a clear description of the changes and the motivation behind them.

## Job Metadata Mapping
For those contributing metadata, the `ALGO` flag is stored numerically as follows:
```
Normal Fast VeryFast All Damped Exact Subrot Eigenval None
     1    2        3   4      5     6      7        8    9 
```
