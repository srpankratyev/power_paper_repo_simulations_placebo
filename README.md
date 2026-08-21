# Powerful Switchback Experiments -- Or Not? (Code)

Companion code for **"Powerful Switchback Experiments -- Or Not?"** Reproduces the Monte Carlo validation on synthetic data and the semi-synthetic placebo study on NYC taxi trip records.

## Repositories

| Directory | Description |
|-----------|-------------|
| [`simulations/`](simulations/) | OFAT Monte Carlo sweeps on simulated switchback data; validates the closed-form variance formula under the paper's DGP. |
| [`nyc_placebo/`](nyc_placebo/) | Placebo switchback validation on public NYC TLC trip durations; compares empirical vs. theoretical standard errors. |

Each subdirectory has its own `README.md`, `requirements.txt`, and `LICENSE`.

## Quick start

**Synthetic simulations**

```bash
cd simulations
pip install -r requirements.txt
jupyter notebook power_paper_simulations.ipynb
```

**NYC placebo validation**

```bash
cd nyc_placebo
pip install -r requirements.txt
jupyter notebook nyc_power_simulation.ipynb
```

Both notebooks write outputs under `./output/` in their respective directories.

## License

Apache License 2.0 — see `LICENSE` in each subdirectory.
