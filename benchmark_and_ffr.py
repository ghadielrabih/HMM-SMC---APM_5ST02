"""Run OU benchmarks, FFR benchmarks, variance diagnostics and PMMH."""
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import particle_filters as pf
from ou_model import THETA, BOUNDS, DT, DT_OBS, ou_coefficients
from pmmh import run_exact_pilot, run_pmmh
from run_support import (Output, begin_stage, complete_stage, parser,
                         set_plot_style)

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=FEDFUNDS"
ALGORITHMS = ["Exact MH", "Bootstrap PMMH", "Bridge PMMH"]
SLUGS = ["exact_mh", "bootstrap_pmmh", "bridge_pmmh"]


def run_benchmark(experiments, grid, repetitions, seed, output, jobs):
    """Keep notebook task ordering and seeds; report and save each completed task."""
    tasks = sorted([(e, n, f) for e in range(len(experiments)) for n in grid for f in pf.PF_ROWS],
                   key=lambda task: -task[1])
    started = perf_counter()
    results = Parallel(n_jobs=1 if pf.GPU else jobs, return_as="generator")(
        delayed(pf.one_experiment)(f, *experiments[e], n, repetitions, [seed, e, n, i])
        for i, (e, n, f) in enumerate(tasks)
    )
    rows, samples = [], {}
    for i, ((e, n, f), result) in enumerate(zip(tasks, results), 1):
        samples[f"experiment{e:02d}_N{n}_{f.lower()}"] = result.pop("loglik_samples")
        rows.append({"experiment": e, "N": n, "filter": f, **result})
        output.table(pd.DataFrame(rows), "benchmark_partial", index=False)
        print(f"[{i}/{len(tasks)}] dataset={e+1:02d} N={n:4d} {f:9s} "
              f"MSE={result['MSE']:.5g} elapsed={(perf_counter()-started)/60:.1f} min", flush=True)
    benchmark = pd.DataFrame(rows)
    output.table(benchmark, "benchmark", index=False)
    output.arrays("loglik_samples", **samples)
    return benchmark


def benchmark_summary(benchmark):
    wide = benchmark.pivot(index=["experiment", "N"], columns="filter",
                           values=["MSE⁻¹", "time (s)"])
    ratio = wide[("MSE⁻¹", "Bridge")] / wide[("MSE⁻¹", "Bootstrap")]
    cost = wide[("time (s)", "Bridge")] / wide[("time (s)", "Bootstrap")]
    return {"configurations": len(wide), "bridge_better_per_run": int((ratio > 1).sum()),
            "bridge_better_per_second": int((ratio / cost > 1).sum()),
            "bootstrap_at_least_twice_better_per_run": int((ratio <= .5).sum()),
            "bootstrap_at_least_twice_better_per_second": int((ratio / cost <= .5).sum()),
            "median_bridge_cost_ratio": float(cost.median())}


def run_ou(args, grid, repetitions):
    import plots
    output = Output(args.out / "ou")
    if args.plots_only:
        require_complete(output)
        with np.load(output.directory / "datasets.npz") as cached:
            datasets = cached["datasets"]
        benchmark = pd.read_csv(output.directory / "benchmark.csv")
    else:
        count, intervals = (2, 10) if args.quick else (16, 100)
        output, record = begin_stage(args, "ou", dict(datasets=count, intervals=intervals,
                                  particle_grid=grid, repetitions=repetitions,
                                  dataset_seed=42, benchmark_seed=1, gpu_seed=0,
                                  theta=THETA), pf.backend_details())
        rng = np.random.default_rng(42)
        a, b, sd = ou_coefficients(1.0)
        datasets = np.zeros((count, intervals + 1))
        for k in range(1, intervals + 1):
            datasets[:, k] = a * datasets[:, k-1] + b + sd * rng.standard_normal(count)
        output.arrays("datasets", datasets=datasets)
        benchmark = run_benchmark(
            [(data, THETA) for data in datasets],
            grid,
            repetitions,
            1,
            output,
            args.jobs
        )
    plots.plot_datasets(datasets, output)
    plots.plot_metric_comparison(benchmark, "Figure 2 — simulated OU datasets", output)
    if args.plots_only:
        repetitions = read_settings(output)["repetitions"]
    comparison = plots.summarize_ou_comparison(benchmark, repetitions, "Current script execution", output)
    output.json(comparison, "estimator_comparison")
    output.json(benchmark_summary(benchmark), "efficiency_summary")
    if not args.plots_only:
        complete_stage(output, record)
    return benchmark


def load_ffr(args):
    source = args.ffr_csv or FRED_URL
    frame = pd.read_csv(source, parse_dates=["observation_date"])
    frame = frame.loc[(frame["observation_date"] >= "1989-01-01") &
                      (frame["observation_date"] <= "2013-12-01"),
                      ["observation_date", "FEDFUNDS"]].copy()
    frame["FEDFUNDS"] = pd.to_numeric(frame["FEDFUNDS"], errors="raise")
    dates = pd.DatetimeIndex(frame["observation_date"])
    expected = pd.date_range("1989-01-01", "2013-12-01", freq="MS")
    if not dates.equals(expected) or not np.isfinite(frame["FEDFUNDS"]).all():
        raise ValueError("Expected 300 finite monthly FFR observations, January 1989–December 2013, in chronological order.")
    return frame, frame["FEDFUNDS"].to_numpy() / 100.0


def run_ffr(args, frame, y, grid, repetitions):
    import plots
    output = Output(args.out / "ffr")
    if args.plots_only:
        require_complete(output)
        benchmark = pd.read_csv(output.directory / "benchmark.csv")
        thetas = pd.read_csv(output.directory / "prior_parameters.csv").to_numpy()
    else:
        prior_count = 2 if args.quick else 16
        output, record = begin_stage(args, "ffr", dict(prior_vectors=prior_count, prior_seed=2015,
                                  benchmark_seed=2, particle_grid=grid, repetitions=repetitions,
                                  observations=len(y), intervals=len(y)-1, bounds=BOUNDS,
                                  data_source=str(args.ffr_csv or FRED_URL),
                                  random_stream="Continues OU stream with --experiment all; fresh seed 0 otherwise."),
                                    pf.backend_details())
        output.table(frame, "data", index=False)
        rng = np.random.default_rng(2015)
        thetas = np.column_stack([rng.uniform(lo, hi, size=prior_count) for lo, hi in BOUNDS])
        output.table(pd.DataFrame(thetas, columns=["θ1", "θ2", "θ3"]), "prior_parameters", index=False)
        benchmark = run_benchmark([(y, theta) for theta in thetas], grid, repetitions, 2, output, args.jobs)
    plots.plot_ffr_series(frame, y, output)
    plots.plot_metric_comparison(benchmark, "Figure 4 — FFR prior parameter draws", output)
    efficiency = benchmark_summary(benchmark)
    prior_sd_pp = [100 * ou_coefficients(1.0, theta)[2] for theta in thetas]
    efficiency["prior_one_month_sd_pp_range"] = [min(prior_sd_pp), max(prior_sd_pp)]
    output.json(efficiency, "efficiency_summary")
    if not args.plots_only:
        complete_stage(output, record)
    return benchmark, thetas


def pilot(args, y):
    theta, covariance, posterior = run_exact_pilot(
        y, DT_OBS, BOUNDS, np.random.default_rng(0),
        n_iter=2000 if args.quick else 20_000, burn_in=500 if args.quick else 5000)
    return theta, covariance, posterior


def save_pilot(output, theta, covariance, posterior):
    output.arrays("pilot", theta_init=theta, prop_cov=covariance, exact_post=posterior)
    output.json({"theta_init": theta, "posterior_sd": posterior.std(axis=0),
                 "posterior_one_month_sd_pp": 100 * ou_coefficients(1.0, theta)[2],
                 "bootstrap_final_step_sd_pp": 100 * ou_coefficients(DT, theta)[2]}, "pilot_summary")


def run_variance(args, y, pilot_values=None):
    import plots
    output = Output(args.out / "variance")
    if args.plots_only:
        require_complete(output)
        settings = read_settings(output)
        grid = settings["particle_grid"]
        table = pd.read_csv(output.directory / "diagnostic.csv")
        diag = {name: {part: [(float(row.variance), float(row.time_seconds))
                             for row in table[(table["filter"] == name) & (table["series"] == part)].itertuples()]
                       for part in ["full", "short"]}
                for name in ["Bootstrap PF", "Bridge PF"]}
    else:
        grid, repeats = ([32, 64], 3) if args.quick else ([256, 512, 1024], 20)
        theta, covariance, posterior = pilot_values if pilot_values is not None else pilot(args, y)
        output, record = begin_stage(args, "variance", dict(particle_grid=grid, repetitions=repeats,
                                  full_observations=len(y), short_observations=51,
                                  short_intervals=50, theta_init=theta), pf.backend_details())
        save_pilot(output, theta, covariance, posterior)
        plots.plot_figure3_ffr(y, theta, output)
        diag, rows, samples = {}, [], {}
        for name, function in [("Bootstrap PF", pf.bootstrap_pf), ("Bridge PF", pf.bridge_pf)]:
            diag[name] = {}
            for part, data in [("full", y), ("short", y[:51])]:
                diag[name][part] = []
                for n in grid:
                    rng = np.random.default_rng(n)
                    started = perf_counter()
                    values = [function(data, theta, n, rng) for _ in range(repeats)]
                    elapsed = (perf_counter()-started) / repeats
                    variance = float(np.var(values, ddof=1))
                    diag[name][part].append((variance, elapsed))
                    samples[f"{name.split()[0].lower()}_{part}_N{n}"] = values
                    rows.append(dict(filter=name, series=part, N=n, variance=variance, time_seconds=elapsed))
                    output.table(pd.DataFrame(rows), "diagnostic", index=False)
                    print(f"Variance: {name}, {part}, N={n}: {variance:.4g}", flush=True)
        output.arrays("loglik_samples", **samples)
    plots.plot_variance(diag, grid, output)
    gains = [
        (vb*tb)/(vg*tg) for (vb, tb),
        (vg, tg) in zip(diag["Bootstrap PF"]["short"], diag["Bridge PF"]["short"])
    ]
    output.json({"variance_cost_gain_range": [min(gains), max(gains)]}, "cost_comparison")
    if not args.plots_only:
        complete_stage(output, record)
    return diag, grid


def run_chain(name, c, y, theta, covariance, particles, iterations):
    if name == "Exact MH":
        likelihood = lambda th, rng: pf.exact_loglik(y, th, DT_OBS)
    elif name == "Bootstrap PMMH":
        likelihood = lambda th, rng: pf.bootstrap_pf(y, th, particles, rng, DT_OBS)
    else:
        likelihood = lambda th, rng: pf.bridge_pf(y, th, particles, rng, DT_OBS)
    chain, acc, elapsed = run_pmmh(likelihood, theta, covariance, BOUNDS, iterations,
                                 np.random.default_rng([42, c]))
    return {"chain": chain, "acc": acc, "time": elapsed}


def run_inference(args, y, pilot_values=None):
    import plots
    output = Output(args.out / "pmmh")
    if args.plots_only:
        require_complete(output)
        settings = read_settings(output)
        burn, count = settings["burn_in"], settings["chains"]
        with np.load(output.directory / "pilot.npz") as cached:
            theta, covariance, posterior = cached["theta_init"], cached["prop_cov"], cached["exact_post"]
        runs = {}
        for name, slug in zip(ALGORITHMS, SLUGS):
            with np.load(output.directory / f"{slug}_chains.npz") as cached:
                runs[name] = [{"chain": chain, "acc": float(acc), "time": float(t)}
                              for chain, acc, t in zip(
                                  cached["chains"],
                                  cached["acceptance"],
                                  cached["seconds"]
                              )]
    else:
        particles, iterations, burn, count = (64, 80, 20, 2) if args.quick else (1024, 2000, 400, 8)
        theta, covariance, posterior = pilot_values if pilot_values is not None else pilot(args, y)
        settings = dict(particles=particles, iterations=iterations, burn_in=burn, chains=count,
                        chain_seed=[42, "chain index"], pilot_seed=0, theta_init=theta,
                        pilot_iterations=2000 if args.quick else 20000, ess_max_lag=250,
                        random_stream="Continues preceding stages with all; fresh GPU stream otherwise.")
        output, record = begin_stage(args, "pmmh", settings, pf.backend_details())
        save_pilot(output, theta, covariance, posterior)
        if args.experiment == "pmmh":
            plots.plot_figure3_ffr(y, theta, output)
        runs = {}
        for name, slug in zip(ALGORITHMS, SLUGS):
            runs[name] = []
            results = Parallel(n_jobs=1 if pf.GPU else args.jobs, return_as="generator")(
                delayed(run_chain)(name, c, y, theta, covariance, particles, iterations) for c in range(count))
            for c, result in enumerate(results, 1):
                runs[name].append(result)
                output.arrays(f"{slug}_chains", chains=np.stack([r["chain"] for r in runs[name]]),
                              acceptance=np.array([r["acc"] for r in runs[name]]),
                              seconds=np.array([r["time"] for r in runs[name]]))
                print(f"{name}: chain {c}/{count}, acceptance={100*result['acc']:.2f}%, "
                      f"time={result['time']:.1f}s", flush=True)
    per_chain, summary = plots.plot_pmmh_diagnostics(runs, posterior, burn, count, output)
    plots.plot_pmmh_posteriors(runs, posterior, burn, output)
    plots.plot_pmmh_selected(runs, posterior, burn, per_chain, output)
    means = per_chain.drop(columns="chain").groupby("algorithm", sort=False).mean(numeric_only=True)
    def ratio(numerator, denominator):
        return float(numerator / denominator) if denominator else None

    reported_acc = means["Acceptance (%)"].round(1)
    reported_ess = means["ESS min"].round(0)
    acceptance_gain = ratio(reported_acc["Bridge PMMH"], reported_acc["Bootstrap PMMH"])
    ess_gain = ratio(reported_ess["Bridge PMMH"], reported_ess["Bootstrap PMMH"])
    output.json({"reported_acceptance_percent": reported_acc.to_dict(),
                 "reported_ESS_min": reported_ess.to_dict(),
                 "acceptance_gain_from_reported_values": acceptance_gain,
                 "ess_gain_from_reported_values": ess_gain,
                 "rounded_acceptance_gain": int(np.rint(acceptance_gain)) if acceptance_gain is not None else None,
                 "rounded_ess_gain": int(np.rint(ess_gain)) if ess_gain is not None else None,
                 "acceptance_gain": ratio(
                     means.loc["Bridge PMMH", "Acceptance (%)"],
                     means.loc["Bootstrap PMMH", "Acceptance (%)"]
                 ),
                 "ess_gain": ratio(
                     means.loc["Bridge PMMH", "ESS min"],
                     means.loc["Bootstrap PMMH", "ESS min"]
                 ),
                 "bootstrap_theta3_relative_bias_percent": 100*(means.loc["Bootstrap PMMH", "Mean θ3"] / posterior[:, 2].mean()-1)}, "inference_comparison")
    terminal_summary = summary.rename(columns={f"Mean θ{i}": f"Mean theta{i}" for i in range(1, 4)})
    print(terminal_summary.to_string(), flush=True)
    if not args.plots_only:
        complete_stage(output, record)
    return theta, posterior, per_chain


def require_complete(output):
    import json
    record = json.loads((output.directory / "run.json").read_text(encoding="utf-8"))
    if record["status"] != "complete":
        raise ValueError(f"Experiment is incomplete: {output.directory}")


def read_settings(output):
    import json
    return json.loads((output.directory / "run.json").read_text(encoding="utf-8"))["settings"]


def main():
    command = parser(__doc__)
    command.add_argument("--experiment", choices=["ou", "ffr", "variance", "pmmh", "all"], default="all")
    command.add_argument("--backend", choices=["auto", "cpu", "cuda"], default="auto")
    command.add_argument("--jobs", type=int, default=-1, help="CPU workers; CUDA always runs one job.")
    command.add_argument(
        "--ffr-csv",
        type=Path,
        help="Local FRED CSV with observation_date and FEDFUNDS (percent)."
    )
    command.add_argument("--repetitions", type=int, help="Benchmark repetitions; default 4096 GPU / 512 CPU.")
    command.add_argument(
        "--plots-only",
        action="store_true",
        help="Replot completed benchmark/diagnostic/PMMH results without running filters."
    )
    args = command.parse_args()
    if args.repetitions is not None and args.repetitions < 2:
        command.error("--repetitions must be at least 2")
    if args.jobs == 0:
        command.error("--jobs cannot be 0")
    set_plot_style()
    if args.plots_only:
        print("Rendering saved results; no filters or chains will run.", flush=True)
    else:
        print(pf.configure_backend(args.backend), flush=True)
    grid = [32, 64] if args.quick else [32, 64, 128, 256, 512, 1024]
    repetitions = args.repetitions if args.repetitions is not None else (8 if args.quick else (4096 if pf.GPU else 512))
    if args.experiment in {"ou", "all"}:
        run_ou(args, grid, repetitions)
    if args.experiment == "ou":
        return
    if args.plots_only:
        frame = pd.read_csv(
            args.out / "ffr" / "data.csv",
            parse_dates=["observation_date"]
        ) if args.experiment in {"ffr", "all"} else None
        y = frame["FEDFUNDS"].to_numpy()/100.0 if frame is not None else None
    else:
        frame, y = load_ffr(args)
    if args.experiment in {"ffr", "all"}:
        run_ffr(args, frame, y, grid, repetitions)
    pilot_values = pilot(args, y) if args.experiment == "all" and not args.plots_only else None
    if args.experiment in {"variance", "all"}:
        run_variance(args, y, pilot_values)
    if args.experiment in {"pmmh", "all"}:
        run_inference(args, y, pilot_values)


if __name__ == "__main__":
    main()
