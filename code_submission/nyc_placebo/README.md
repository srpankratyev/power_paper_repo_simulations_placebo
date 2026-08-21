# Powerful Switchback Experiments -- Or Not? (NYC Placebo Validation)

This directory contains companion code for the semi-synthetic placebo validation in **"Powerful Switchback Experiments -- Or Not?"** It re-randomizes switchback treatment on fixed NYC TLC trip durations and compares the empirical ATE standard error to the closed-form variance formula from the paper.

## Contents

* `nyc_power_simulation.ipynb`: Main notebook. Runs monthly placebo Monte Carlo simulations (2024) and produces summary tables and figures.
* `sim_utils/nyc_power_sim.py`: Data loading, variance decomposition, theoretical SE, and checkpointed placebo MC logic used by the notebook.
* `sim_utils/data_prep.py`: Extended NYC data-prep utilities (CUPAC / multi-window pipeline).
* `sim_utils/power_nyc_utils.py`: Earlier standalone placebo-validation helpers.

## Requirements

Python 3 and:

* `numpy`
* `pandas`
* `matplotlib`
* `statsmodels`
* `pyarrow` (parquet I/O for TLC trip data)

Install with:

```bash
pip install -r requirements.txt
```

## Usage

1. Open and run `nyc_power_simulation.ipynb` in Jupyter or Databricks.
2. The notebook downloads NYC yellow taxi trip records (cached under `./output/data_cache/`), runs placebo simulations (checkpoints under `./output/sim_results/`), and writes `./output/nyc_placebo_validation.csv` plus `./output/nyc_theo_vs_emp.png`.

Set `TEST_MODE = True` in the notebook for a short smoke run (3 months, 50 simulations).

## Data

Trip records are fetched from the [NYC TLC trip record data portal](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page). No data files are bundled with this repository.

## License

This project is licensed under the Apache License 2.0 — see [LICENSE](LICENSE).
