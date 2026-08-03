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
Improving our ML models requires real-world timing data. If you have completed jobs, you can contribute metadata:
1. Run the data ingestion script:
   ```bash
   python scripts/run_dataingestion.py --app vasp --input ./dir/to/input/files
   ```
2. Share the generated CSV file with the PerfPredict maintainers.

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
