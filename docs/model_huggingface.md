# Regression model distribution
Regression model distribution is managed as a gated model using Hugging Face Hub ([link](https://huggingface.co/nicholasc-nscc/perf-predict)).

After applying for access and obtaining approval, the models can be downloaded for use from Hugging Face Hub's web UI. `run_perfpredict.py` will assume that the models are in the current working directory.

The random forest models trained using `scikit-learn` are distributed using `skops`, which is more secure than `pickle` based serialisation formats.

The scripts that generated the datasets behind these models (Materials Project sampling and VASP input generation) live in the `training/` folder of the same Hugging Face repository. The training pipeline itself (`train.py`) remains in this repository.