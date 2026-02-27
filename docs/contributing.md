# Contribution job metadata
Contributing your job metadata allows for `perf-predict` to have better trained models, enabling better function for users! 

- Run data ingestion script
```
python scripts/run_dataingestion.py --app vasp --input-dir ./dir/to/input/files
```
- Share the csv file generated with your NSCC point of contact

Future mechanism being considered is to integrate `perf-predict` into PBS, such that a flag in the PBS job script is sufficient to perform the data ingestion automatically and storing the results in a central database.

## Job metadata documentation
- ALGO is stored as a numeric flag, in the event that ALGO is used as a feature for model training in the future. The mapping is defined as follows:
```
Normal Fast VeryFast All Damped Exact Subrot Eigenval None
     1    2        3   4      5     6      7        8    9 
```