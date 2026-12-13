"""Run the fixed-parameter, rare-endpoint OU experiments."""
import numpy as np
import pandas as pd

from ou_model import THETA, X0, Y, DT, N, ou_coefficients, ou_logpdf, log_G_bridge
from particle_filters import (OUBootstrap, OUBridge, run_filter,
                             repeat_filter_fixed_endpoints, fixed_endpoint_metrics)
from run_support import begin_stage, complete_stage, parser, set_plot_style


def run(args):
    set_plot_style()
    import plots

    repetitions = 8 if args.quick else 50
    sweep_repetitions = 8 if args.quick else 100
    grid = [32, 64, 128] if args.quick else [32, 64, 128, 256, 512, 1024]
    settings = dict(theta=THETA, x0=X0, endpoint=Y, dt=DT, particles=N,
                    repetitions=repetitions, sweep_repetitions=sweep_repetitions,
                    particle_grid=grid, population_plot_particles=128,
                    population_plot_seed=42, bootstrap_sweep_seed=42, bridge_sweep_seed=43)
    output, record = begin_stage(args, "fixed_endpoint", settings, {"backend": "cpu", "precision": "float64"})

    assert np.allclose(ou_coefficients(0.0), (1.0, 0.0, 0.0))
    product = (log_G_bridge(0.1, 0.0, 0.02, X0)
               + log_G_bridge(0.2, 0.1, 0.04, 0.02)
               + log_G_bridge(0.99, 0.2, 0.14, 0.04))
    assert np.isclose(product, ou_logpdf(Y, 0.14, DT))
    a, b, sd = ou_coefficients(1.0)
    mean = a * X0 + b
    exact = float(ou_logpdf(Y, X0, 1.0))
    output.table(pd.Series({"Long-run mean mu": THETA[0] / THETA[1],
                           "One-unit transition mean": mean,
                           "One-unit transition standard deviation": sd,
                           "Endpoint z-score": (Y - mean) / sd,
                           "Exact endpoint log-likelihood": exact}, name="Value"), "analytical_reference")
    plots.plot_genealogies(output)
    plots.plot_populations(output)

    samples = {}
    for k, (name, fk) in enumerate([("Bootstrap", OUBootstrap), ("Bridge", OUBridge)]):
        samples[name] = np.array([run_filter(fk, X0, Y, seed=1000 * k + r).logLt
                                  for r in range(repetitions)])
        print(f"{name}: {repetitions} fixed-endpoint repetitions complete", flush=True)
    output.arrays("boxplot_loglik_samples", **samples)
    summary = pd.DataFrame({name: fixed_endpoint_metrics(v, exact) for name, v in samples.items()}).T
    output.table(summary, "boxplot_metrics")
    plots.plot_endpoint_boxplots(samples, repetitions, output)

    records, sweep_samples = [], {}
    for n in grid:
        for name, fk, seed in [("Bootstrap", OUBootstrap, 42), ("Bridge", OUBridge, 43)]:
            values = repeat_filter_fixed_endpoints(fk, n, sweep_repetitions, seed)
            sweep_samples[f"{name.lower()}_N{n}"] = values
            records.append({"N": n, "Filter": name, **fixed_endpoint_metrics(values, exact)})
            output.table(pd.DataFrame(records), "sweep_metrics", index=False)
            print(f"N={n:4d} {name:9s}: {sweep_repetitions} repetitions complete", flush=True)
    output.arrays("sweep_loglik_samples", **sweep_samples)
    sweep_summary = plots.plot_endpoint_sweep(pd.DataFrame(records), grid, sweep_repetitions, output)
    output.json(sweep_summary, "sweep_summary")
    complete_stage(output, record)


def main():
    args = parser(__doc__).parse_args()
    run(args)


if __name__ == "__main__":
    main()
