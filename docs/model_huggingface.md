# Regression model distribution
Regression model distribution is managed as a gated model using Hugging Face Hub ([link](https://huggingface.co/nicholasc-nscc/perf-predict)).

After applying for access and obtaining approval, the models can be downloaded for use from Hugging Face Hub's web UI. `run_perfpredict.py` will assume that the models are in the current working directory.

The random forest models trained using `scikit-learn` are distributed using `skops`, which is more secure than `pickle` based serialisation formats.