# Installation
Install `perf-predict`, for instance using `pip (venv)`:
```
git clone git@github.com:nsccsg/perf-predict.git
cd perf-predict
python -m venv .venv
source ./.venv/bin/activate
pip install -r requirements.all_nodev.txt
pip install . 
python scripts/run_perfpredict.py -V
```
Note that using `requirements.all_nodev.txt` installs dependencies for **all** functionalities of `perf-predict`, which may not be necessary depending on the scientific software that you are interested to use.

Navigate to scientific software of interest:
- [VASP](#vasp)

Alternatively, if you use `uv`, you may follow the instructions under [Development](#dev) to install `perf-predict` using `uv`.
## Optional installation components
### VASP <a name="vasp"></a>
Install `perf-predict` for VASP functionality only:
```
pip install -r requirements.vasp.txt
pip install .
python scripts/run_perfpredict.py -V
```
#### pymatgen
Optionally, you may install `pymatgen` and `mp-api` which is used to generate inputs for initial data collection of VASP metadata for model training.
```
pip install -r requirements.pmg.txt
pip install .
python scripts/run_perfpredict.py -V
```
You'll need to separately generate an API key to access [Materials Project API](https://next-gen.materialsproject.org/api).
## Dependency coverage
Currently tested on following software components:
- Python 3.10, 3.11, 3.12, 3.13, 3.14
	- `numpy>=2.2.4,<=2.4.0`
	- `pandas>=2.2.3,<=2.3.3`
	- `scikit-learn>=1.7.0,<=1.8.0`
	- `skops==0.13.0`
	- `matplotlib>=3.10.8`
- VASP
	- `pymatgen>=2025.2.1,<=2025.10.7`
	- `mp-api>=0.45.12,<=0.45.15`
	- `spglib==2.6.0`
# Development <a name="dev"></a>
We use `uv` to manage the development environment and generate `requirements.txt` files for installation via `conda` and `pip`. One advantage of using `uv` is that there is no need to activate a `venv` or `conda` env each time the shell is reloaded.
## Basic usage
```
git clone git@github.com:nsccsg/perf-predict.git
cd perf-predict
uv sync --no-dev --all-groups
uv run scripts/run_perfpredict.py -V
```
### Exporting current environment
```
uv export --no-dev --all-groups --format requirements.txt --output-file requirements.all_nodev.txt
```
## Additional installations
Dependencies for specific scientific software are separated to produce a smaller environment for the end user.
### VASP
To use `vasp` functionality:
```
uv sync --group vasp
```
Optionally install `pymatgen`, which is used to generate input datasets using structures from the Materials Project database.
```
uv sync --group pmg
```