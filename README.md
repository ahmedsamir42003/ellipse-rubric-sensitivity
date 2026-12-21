# ellipse-rubric-sensitivity

This project runs the essay-sampling, rubric-sensitivity, evaluation, and semantic-analysis scripts from one entry point: `main.py`.

## Setup and run

The commands below are for Windows PowerShell. Run them from the project folder:

```powershell
# Create a virtual environment (first run only)
py -3.14 -m venv .venv

# Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# Install the project dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Run the complete pipeline
python main.py
```

The virtual environment must be activated whenever you run the project again:

```powershell
.\.venv\Scripts\Activate.ps1
python main.py
```

## What `main.py` runs

`main.py` runs these steps in order:

1. Creates stratified development and evaluation samples from `data/combined_data.csv`.
2. Runs the experiment script in `src/run_exp.py`.
3. Runs the evaluation script in `src/evaluation.py`.
4. Runs the semantic sensitivity analysis in `src/semantic.py`.

The default input file is `data/combined_data.csv`. To use another input CSV:

```powershell
python main.py --input path\to\input.csv
```

Optional sampling parameters are also available:

```powershell
python main.py --input data\combined_data.csv --n-dev 4 --n-eval 10
```

Results and analysis tables are written under the `results/` directory. The pipeline may also create or update experiment-tracking artifacts used by the project.

## Deactivate the environment

When finished, deactivate the virtual environment with:

```powershell
deactivate
```
