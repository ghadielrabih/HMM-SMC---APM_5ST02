# Sequential Monte Carlo with Highly Informative Observations

Partial numerical reproduction of Del Moral and Murray (2015), for **Hidden Markov Models and Sequential Monte-Carlo Methods (APM_5ST02)**.

Abdel Hamid Cherkaoui, Eliott Jacobé, Georges El Boustany, Ghadi El Rabih.

The project addresses two questions:

1. At fixed Ornstein–Uhlenbeck (OU) parameters, how does a Bridge particle filter compare with Bootstrap for estimating the likelihood?
2. On Federal Funds Rate (FFR) data, how does the choice of likelihood estimator affect particle marginal Metropolis–Hastings (PMMH)?

The notebook presents the methods and numerical results. The Python scripts run the experiments and export figures, diagnostic tables and simulation results.

## Files

| File | Purpose |
|---|---|
| `SMC Georges - English.ipynb` | Executed notebook with the project results |
| `ou_model.py` | OU transition law, guiding potentials and constants |
| `particle_filters.py` | Fine-grid and vectorized Bootstrap/Bridge filters |
| `pmmh.py` | Exact MH, PMMH, pilot tuning and MCMC ESS |
| `plots.py` | Figures and diagnostic tables |
| `fixed_endpoint.py` | Rare-endpoint trajectories, boxplots and particle-count sweep |
| `benchmark_and_ffr.py` | OU/FFR benchmarks, variance diagnostic and PMMH |
| `run_support.py` | Command-line options and file exports |
| `outputs/` | Generated results, excluded from Git by default |

## Environment

Use Python 3.12. Install the dependencies in an isolated environment.

For CPU execution:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1`, then run the same installation command.

For CUDA 12 execution, install `requirements-gpu.txt` instead of `requirements.txt`. This adds CuPy 13.6.0 and requires a compatible NVIDIA driver. Use one CuPy installation per environment.

Calculations use double precision. The reference notebook results were obtained with an NVIDIA RTX 4000 Ada GPU. Each script run records its hardware and package versions in `run.json`.

## Run experiments

Run commands from this folder. Each script also accepts `--help`.

Fixed-endpoint experiments (CPU):

```bash
python fixed_endpoint.py
```

Run the OU benchmark, FFR benchmark, variance diagnostic and PMMH in sequence:

```bash
python benchmark_and_ffr.py --experiment all
```

Run one experiment:

```bash
python benchmark_and_ffr.py --experiment ou
python benchmark_and_ffr.py --experiment ffr
python benchmark_and_ffr.py --experiment variance
python benchmark_and_ffr.py --experiment pmmh
```

`variance` and `pmmh` calculate their own exact-MH pilot. They do not require either benchmark. Both also output the first-four-interval FFR trajectory comparison. `all` calculates the pilot once, then runs the variance diagnostic before PMMH.

The default `--backend auto` uses a compatible NVIDIA CUDA GPU when CuPy is installed and working, and otherwise uses the CPU. AMD and Apple GPUs use the CPU backend in this implementation. Use `--backend cpu` to select CPU explicitly, or `--backend cuda` to require CUDA. CPU runs use 512 benchmark repetitions by default, GPU runs 4096. CPU workers default to all cores and can be limited with `--jobs 4`. GPU tasks run sequentially, each using the GPU internally.

For a small installation check:

```bash
python fixed_endpoint.py --quick --out outputs/quick
python benchmark_and_ffr.py --experiment all --quick --out outputs/quick
```

**Quick runs use reduced settings for functional checks.** The default experimental settings are: 16 OU series with 100 intervals, 16 FFR prior draws, six particle counts, 20 repetitions for the FFR variance diagnostic, and eight PMMH chains with 1024 particles, 2000 iterations and 400 burn-in iterations. The separate fixed-endpoint variance sweep uses 100 repetitions, not 4096.

## Data

FFR experiments download the FRED `FEDFUNDS` CSV and select the 300 monthly observations from January 1989 through December 2013. Rates are converted from percent to decimals. The FFR benchmark saves the selected data in `outputs/ffr/data.csv`.

To run without downloading again, supply a FRED-format CSV:

```bash
python benchmark_and_ffr.py --experiment all --ffr-csv outputs/ffr/data.csv --out outputs/new_run
```

The CSV must contain `observation_date` and `FEDFUNDS`, with rates in **percent**. Missing, duplicated or out-of-order months are rejected.

## Outputs

Every experiment writes to its own subfolder under `outputs/`, or under the root given by `--out`. Existing completed or interrupted runs are protected: choose a new output root, or explicitly pass `--overwrite` to replace an experiment's files.

| Subfolder | Main outputs |
|---|---|
| `fixed_endpoint/` | Analytical reference, 512-particle genealogies, 128-particle populations, 50-repeat boxplots, 100-repeat sweep, variance plot and summary |
| `ou/` | Simulated datasets, six-panel benchmark, MSE scatterplot, bias/variance/MSE counts and median MSE ratio |
| `ffr/` | Selected data, prior parameters, FFR series, six-panel benchmark and performance counts |
| `variance/` | Pilot, FFR particle paths, full/short-series variance diagnostic and cost-adjusted gains |
| `pmmh/` | Pilot, all chains, per-chain/aggregate tables, all-parameter traces/posteriors, volatility view, full/selected diagnostic plots and gain summaries |

Figures are saved as **vector PDF and PNG**. Tables use CSV, arrays and chains use compressed NPZ, and settings/summaries use JSON. `run.json` records completion status, parameters, package versions, backend and source hashes. Importing a module does not run experiments or create output files.

Benchmark progress prints after each filter/configuration. Partial metric tables are saved as each configuration finishes. PMMH progress prints and saves after each chain. These partial files aid inspection but do not implement automatic restart/resume after interruption.

### Regenerate plots from completed results

Reuse saved benchmark tables, variance diagnostics and chains to regenerate plots:

```bash
python benchmark_and_ffr.py --experiment all --plots-only
```

Alternatively select `ou`, `ffr`, `variance` or `pmmh`. Use the same `--out` root as the original run. This redraws the statistical figures and tables. The particle-path figures remain the files created during the original run. It does not change measured timings.

## Reproducibility and interpretation

Both vectorized filters use ten exact propagation jumps per observation interval. The Bridge filter adds adaptive resampling and guiding-potential ratios. We estimate an unbiased **likelihood**, not an unbiased log-likelihood.

GPU computations use one global CuPy random stream. With `--experiment all`, the experiment sequence is: OU benchmark, FFR benchmark, variance diagnostic, PMMH. Running just one experiment starts a fresh GPU stream with seed 0, so its draws can differ from that experiment inside a full run. Different repetition counts, block sizes, backends or implementations can also change the draws. The experimental settings are the same for individual and combined runs, but their GPU random draws may differ. The reference notebook uses the complete sequence with the default GPU settings.

Timings and comparisons per second depend on hardware and current machine load. Exact quantities should agree to numerical precision. Monte Carlo estimates require interpretation together with their repeated-run variability. The reported PMMH ESS is the minimum across the three parameter ESS values, using the notebook's autocorrelation truncation at lag 250.

The article's 21.4% Bridge PMMH acceptance rate with 256 particles and 100,000 iterations is a reference result, not an output of our 1024-particle, 2000-iteration experiment.

## References

- Pierre Del Moral and Lawrence M. Murray (2015), *Sequential Monte Carlo with Highly Informative Observations*.
- Nicolas Chopin's [`particles` package](https://github.com/nchopin/particles), used for the fine-grid particle filters.
- Federal Reserve Bank of St. Louis, [Federal Funds Effective Rate (`FEDFUNDS`)](https://fred.stlouisfed.org/series/FEDFUNDS).
