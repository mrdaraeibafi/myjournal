# K-Batch-Sync: Analysis and Simulation

CTMC analysis, discrete-event simulation, and learning experiments for K-Batch-Synchronous aggregation with heterogeneous workers.

## Installation

Use Python 3.10 or newer. From the repository root, install the dependencies:

```bash
python -m pip install numpy scipy matplotlib simpy torch torchvision
```

PyTorch and torchvision are needed only for the learning experiments.

## Scripts and Usage

Run the following commands from the repository root.

### 1. CTMC model

**`limited_ctmc_kbatch_sync_lumped_grouped_metrics.py`** implements the grouped, lumped CTMC model and computes stationary performance metrics, including the aggregation rate. It is imported by the analysis scripts below; it does not need to be run separately.

Keep this file alongside the CTMC plotting scripts and the DES script when CTMC comparison is enabled.

### 2. Aggregation time versus K

**`run_ctmc_time_vs_K.py`** solves the CTMC for the specified configurations and plots the selected time metric against the aggregation threshold `K`.

```bash
python run_ctmc_time_vs_K.py
```

Edit `GROUPS`, `CONFIGS`, and `TIME_METRIC` in the script before running. The repository includes the corresponding output folder `ctmc_plots_vs_K/`.

### 3. Aggregation time versus J

**`run_ctmc_time_vs_J.py`** solves the CTMC and plots the equal-share metric `T_job_equal_share = J * T_agg` against `J`. It produces a separate plot for each `B` and a combined plot for all configured `(B, K)` pairs. Unlike the K-sweep script, it has no `TIME_METRIC` selector; the plotted metric is fixed.

```bash
python run_ctmc_time_vs_J.py
```

Edit `GROUPS` and `CONFIGS` in the script before running. The results table includes both `T_agg` and `T_job_equal_share`; plots use only `T_job_equal_share` and are saved as PNG and PDF files in `ctmc_plots_vs_J/`.

### 4. Discrete-event simulation and CTMC validation

**`des_kbatch_sync.py`** independently simulates worker completions, buffering, and aggregation events. It estimates the aggregation rate and time metrics and supports comparison with CTMC results.

```bash
python des_kbatch_sync.py
```

Edit `GROUPS`, `CONFIGS`, and the simulation settings in the script. Results and run settings are saved in `des_outputs/` as CSV and JSON files.

### 5. MNIST learning experiments

**`kbatch_sync_simpy_torch_ksweep_target.py`** combines SimPy worker timing with PyTorch gradients. It compares different values of `K`, records learning trajectories, and reports the simulated time to reach a target loss. This experiment uses one active round (`J=1`); it is not driven by the CTMC solver.

Example MNIST run:

```bash
python kbatch_sync_simpy_torch_ksweep_target.py --dataset mnist --rates 2.0 2.0 2.0 2.0 2.0 0.5 0.5 0.5 0.5 0.5 --B 1 --K-values 1 2 4 8 10 --rounds 200 --batch-size 32 --lr 0.05 --seed 42 --target-loss 0.5 --output mnist_k_comparison
```

Regenerate plots from saved results:

```bash
python kbatch_sync_simpy_torch_ksweep_target.py --plot-only --output mnist_k_comparison
```

Display all available options:

```bash
python kbatch_sync_simpy_torch_ksweep_target.py --help
```

MNIST data are stored under `data/`. Reported learning times are **simulation times**, not computer execution times. A target may not be reached within the selected number of rounds.

### 6. Quadratic-objective MSE experiments

**`quadratic_ctmc_mse_bundle/`** contains a separate quadratic-learning experiment:

| File | Purpose |
|------|---------|
| `quadratic_ctmc_mse.py` | Computes exact quadratic MSE curves, theoretical bounds, and simulation comparisons. |
| `quadratic_config.json` | Defines worker groups, model configurations, and learning parameters. |
| `test_quadratic_ctmc_mse.py` | Tests the quadratic model implementation. |
| `README_quadratic_ctmc_mse.md` | Documents the model assumptions and outputs. |
| `limited_ctmc_kbatch_sync_lumped_grouped_metrics.py` | Supplies the CTMC timing model used by this experiment. |

Run the experiment:

```bash
cd quadratic_ctmc_mse_bundle
python quadratic_ctmc_mse.py --config quadratic_config.json --out quadratic_results
```

Run its tests:

```bash
python -m unittest test_quadratic_ctmc_mse.py
```

## Main Parameters

| Parameter | Meaning |
|-----------|---------|
| `GROUPS` | Worker groups: `(worker_count, service_rate)`. |
| `K` | Number of updates required for aggregation, not necessarily distinct workers. |
| `B` | Maximum contribution per worker to an aggregation in the CTMC/DES model. |
| `J` | Capacity parameter in the CTMC/DES model, with worker capacity `b = B * J`. |

The mean inter-aggregation time is `T_agg = 1 / aggregation_rate`. The optional equal-share metric is `T_job_equal_share = J * T_agg`; it is **not an explicitly measured job completion time**.

## Notes

- Match worker groups, `B`, `J`, `K`, and time metrics when comparing CTMC and DES outputs; script defaults may differ.
- CTMC state spaces can grow quickly. Start with small configurations to check runtime and memory usage.
- The CTMC/DES capacity model and the MNIST learning experiment have different scopes; do not assume they are identical implementations.
