"""Scientific figures and tables, exported to an explicit output directory."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ou_model import (THETA, X0, Y, N, DT, T_STEPS, C_BOOT, C_BRIDGE, C_EXACT,
                      ou_coefficients, ou_logpdf, ou_bridge_moments)
from particle_filters import (OUBootstrap, OUBridge, run_filter, ancestral_paths,
                             resampling_times)
from pmmh import compute_mcmc_ess

METRICS = ["MSE⁻¹", "ESS", "CAR"]
loglik_exact = ou_logpdf(Y, X0, 1.0)


def plot_genealogies(output):
    pf_bootstrap = run_filter(OUBootstrap, X0, Y, store_history=True, seed=42)
    pf_bridge = run_filter(OUBridge, X0, Y, store_history=True, seed=42)
    times = np.arange(T_STEPS) * DT
    t_fine = np.linspace(0, 1, 201)
    bridge_mean, bridge_sd = ou_bridge_moments(t_fine, X0, Y)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    panels = [(axes[0], pf_bootstrap, C_BOOT, 'Bootstrap PF'), (axes[1], pf_bridge, C_BRIDGE, 'Bridge PF')]
    for ax, pf, color, name in panels:
        ax.plot(times, ancestral_paths(pf), color=color, alpha=0.15, linewidth=0.6)
        ax.plot(t_fine, bridge_mean, '--', color=C_EXACT, linewidth=1.3, label='Exact OU bridge: mean ± 2 SD')
        ax.fill_between(
            t_fine,
            bridge_mean - 2 * bridge_sd,
            bridge_mean + 2 * bridge_sd,
            color=C_EXACT,
            alpha=0.08
        )
        ax.scatter([0, 1], [X0, Y], color=C_EXACT, zorder=5, s=25)
        ax.set_title(f'{name} — log ẑ = {pf.logLt:.2f}  (exact : {loglik_exact:.2f})')
        ax.set_xlabel('Time $t$')
        ax.set_xlim(0, 1)
    for t_rs in resampling_times(pf_bridge):
        axes[1].axvline(t_rs, color='#999999', linewidth=0.8, zorder=0)
    axes[0].set_ylabel('State $X_t$')
    axes[0].set_ylim(-0.06, 0.2)
    axes[1].legend(loc='upper left', frameon=False)
    fig.suptitle(f'One OU interval with an extreme observation — N = {N} particles')
    plt.tight_layout()
    output.figure(plt.gcf(), 'ou_genealogies')



def plot_populations(output):
    def plot_particle_populations():
        state = np.random.get_state()
        try:
            filters_128 = {
                name: run_filter(fk, X0, Y, n_particles=128, store_history=True, seed=42) for name,
                fk in [('Bootstrap', OUBootstrap), ('Bridge', OUBridge)]
            }
            figure, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
            t = np.arange(T_STEPS) * DT
            for ax, name, color in zip(axes, ['Bootstrap', 'Bridge'], [C_BOOT, C_BRIDGE]):
                pf = filters_128[name]
                ax.plot(t, np.asarray(pf.hist.X), color=color, alpha=0.15, linewidth=0.7)
                ax.scatter([0, 1], [X0, Y], color=C_EXACT, s=25, zorder=5)
                ax.set(title=name, xlabel='Time', xlim=(0, 1), ylim=(-0.06, 0.2))
            for t_rs in resampling_times(filters_128['Bridge']):
                axes[1].axvline(t_rs, color='#999999', linestyle='--', linewidth=0.7)
            axes[0].set_ylabel('OU state')
            figure.tight_layout()
            output.figure(plt.gcf(), 'ou_particle_populations')
        finally:
            np.random.set_state(state)
    plot_particle_populations()



def plot_endpoint_boxplots(logliks, repetitions, output):
    R = repetitions
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    jitter = np.random.default_rng(0).uniform(-0.08, 0.08, R)
    for ax, (name, color) in zip(axes, [('Bootstrap', C_BOOT), ('Bridge', C_BRIDGE)]):
        ax.boxplot(logliks[name], widths=0.4, showfliers=False)
        ax.scatter(1 + jitter, logliks[name], color=color, alpha=0.6, s=18, zorder=3)
        ax.axhline(loglik_exact, color=C_EXACT, ls='--', lw=1.2, label=f'Exact ({loglik_exact:.2f})')
        ax.set_xticks([1], [f'{name} PF'])
        ax.set_title(f'{name} : {R} log L̂ estimates (N = {N})')
        ax.legend(frameon=False, loc='lower right')
    axes[0].set_ylabel('log L̂')
    plt.tight_layout()
    output.figure(plt.gcf(), 'ou_endpoint_boxplots')



def plot_endpoint_sweep(fixed_sweep_results, N_FIXED_GRID, R_FIXED_SWEEP, output):
    from importlib.metadata import version
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, metric in zip(axes, ['Bias', 'Variance', 'MSE']):
        for name, color in [('Bootstrap', C_BOOT), ('Bridge', C_BRIDGE)]:
            data = fixed_sweep_results[fixed_sweep_results['Filter'] == name]
            ax.plot(data['N'], data[metric], marker='o', color=color, label=name)
        ax.set_xscale('log', base=2)
        ax.set_xticks(N_FIXED_GRID, N_FIXED_GRID)
        if metric == 'Bias':
            ax.axhline(0, color=C_EXACT, linestyle='--', alpha=0.5)
        else:
            ax.set_yscale('log')
        ax.set_xlabel('Number of particles')
        ax.set_ylabel(metric)
        ax.set_title(f'Empirical {metric.lower()}')
        ax.legend(frameon=False)
    fig.suptitle(f'Fixed OU endpoints: 0 to 0.15, R = {R_FIXED_SWEEP}')
    fig.tight_layout()
    output.figure(plt.gcf(), 'ou_endpoint_metrics')
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for name, color in [('Bootstrap', C_BOOT), ('Bridge', C_BRIDGE)]:
        data = fixed_sweep_results[fixed_sweep_results['Filter'] == name]
        ax.plot(data['N'], data['Variance'], marker='o', color=color, label=name)
    ax.set_xscale('log', base=2)
    ax.set_xticks(N_FIXED_GRID, N_FIXED_GRID)
    ax.set_yscale('log')
    ax.set_xlabel('Number of particles')
    ax.set_ylabel('Log-likelihood variance')
    ax.legend(frameon=False)
    fig.tight_layout()
    output.figure(plt.gcf(), 'ou_endpoint_variance')
    fixed_sweep_at_128 = fixed_sweep_results[fixed_sweep_results['N'] == 128].set_index('Filter')
    fixed_sweep_ratio = fixed_sweep_at_128.loc[
        'Bootstrap',
        'Variance'
    ] / fixed_sweep_at_128.loc['Bridge', 'Variance']
    fixed_sweep_summary = {
        'versions': {'numpy': np.__version__, 'particles': version('particles')},
        'repetitions': R_FIXED_SWEEP,
        'particle_counts': N_FIXED_GRID,
        'reference_N': 128,
        'x0': float(X0),
        'endpoint': float(Y),
        'theta': list(THETA),
        'dt': float(DT),
        'exact_loglik': float(loglik_exact),
        'bootstrap_mean': float(fixed_sweep_at_128.loc['Bootstrap', 'Mean']),
        'bridge_mean': float(fixed_sweep_at_128.loc['Bridge', 'Mean']),
        'variance_ratio': float(fixed_sweep_ratio)
    }
    output.table(fixed_sweep_at_128.round(4), 'endpoint_N128')
    print(f'N = 128, R = {R_FIXED_SWEEP}, exact log L = {loglik_exact:.4f}')
    print(f"Bootstrap mean: {fixed_sweep_summary['bootstrap_mean']:.4f}")
    print(f"Bridge mean: {fixed_sweep_summary['bridge_mean']:.4f}")
    print(f'Variance reduction factor: {fixed_sweep_ratio:.2f}')
    return fixed_sweep_summary


def plot_datasets(datasets, output):
    D_SETS = len(datasets)
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(datasets.T, color=C_BRIDGE, alpha=0.4, linewidth=0.8)
    ax.axhline(THETA[0] / THETA[1], color=C_EXACT, ls='--', lw=1, label='Long-run mean $\\theta_1/\\theta_2$')
    ax.set_xlabel('Time')
    ax.set_ylabel('OU state')
    ax.set_title(f'{D_SETS} independent OU realizations (fixed θ, x₀ = 0)')
    ax.legend(frameon=False)
    plt.tight_layout()
    output.figure(plt.gcf(), 'ou_simulated_series')



def plot_metric_comparison(bench, title, output):
    bench = bench.copy()
    for m in METRICS:
        bench[f'{m}/t'] = bench[m] / bench['time (s)']
    all_metrics = METRICS + [f'{m}/t' for m in METRICS]
    wide = bench.pivot_table(index=['experiment', 'N'], columns='filter', values=all_metrics + ['time (s)'])
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    for ax, metric in zip(axes.flat, all_metrics):
        x, y_ = (wide[metric, 'Bootstrap'], wide[metric, 'Bridge'])
        ratio = y_ / x
        colors = np.where(ratio >= 2, '#d62728', np.where(ratio <= 0.5, '#1f77b4', '#999999'))
        sizes = 6 * np.array(wide.index.get_level_values('N')) / 32
        ax.scatter(x, y_, s=sizes, c=colors, alpha=0.7, edgecolors='none')
        lo, hi = (min(x.min(), y_.min()) / 2, max(x.max(), y_.max()) * 2)
        ax.plot([lo, hi], [lo, hi], color=C_EXACT, lw=0.8)
        name = metric.replace('/t', '')
        label = f'{name}(z)' + (' · Mean(t)⁻¹' if metric.endswith('/t') else '')
        ax.set(
            xscale='log',
            yscale='log',
            xlim=(lo, hi),
            ylim=(lo, hi),
            xlabel='Bootstrap',
            ylabel='Bridge',
            title=label
        )
    axes[
        0,
        0
    ].annotate('per run', (-0.32, 0.5), xycoords='axes fraction', rotation=90, va='center', fontsize=12)
    axes[
        1,
        0
    ].annotate('÷ mean runtime (article)', (-0.32, 0.5), xycoords='axes fraction', rotation=90, va='center', fontsize=12)
    fig.suptitle(f'{title} — area ∝ N; red: Bridge ≥ 2× better, blue: Bootstrap ≥ 2× better')
    plt.tight_layout()
    output.figure(plt.gcf(), 'metric_comparison')
    cost = (wide['time (s)', 'Bridge'] / wide['time (s)', 'Bootstrap']).median()
    print(f'Median cost per run: Bridge = {cost:.1f} × Bootstrap')
    output.table(
        pd.DataFrame({m: {'Bridge ≥ 2× better': int((wide[m, 'Bridge'] >= 2 * wide[m, 'Bootstrap']).sum()), 'Bootstrap ≥ 2× better': int((wide[m, 'Bootstrap'] >= 2 * wide[m, 'Bridge']).sum()), 'Bridge better (total)': int((wide[m, 'Bridge'] > wide[m, 'Bootstrap']).sum())} for m in all_metrics}),
        'metric_win_counts'
    )

def summarize_ou_comparison(benchmark, repetitions, provenance, output):
    required = {'MSE', 'Bias', 'Variance'}
    if not required.issubset(benchmark.columns):
        raise ValueError('Re-run the OU benchmark cell to retain its bias, variance and MSE.')
    wide = benchmark.pivot(index=['experiment', 'N'], columns='filter', values=list(required))
    bootstrap_mse = wide['MSE', 'Bootstrap'].to_numpy()
    bridge_mse = wide['MSE', 'Bridge'].to_numpy()
    wins = {
        'MSE': int((bridge_mse < bootstrap_mse).sum()),
        'absolute bias': int((wide['Bias', 'Bridge'].abs() < wide['Bias', 'Bootstrap'].abs()).sum()),
        'variance': int((wide['Variance', 'Bridge'] < wide['Variance', 'Bootstrap']).sum())
    }
    simultaneous = (bridge_mse < bootstrap_mse) & (wide['Bias', 'Bridge'].abs().to_numpy() < wide['Bias', 'Bootstrap'].abs().to_numpy()) & (wide['Variance', 'Bridge'].to_numpy() < wide['Variance', 'Bootstrap'].to_numpy())
    result = {
        'provenance': provenance,
        'configurations': len(wide),
        'repetitions': int(repetitions),
        'median_mse_ratio_bootstrap_over_bridge': float(np.median(bootstrap_mse / bridge_mse)),
        'bridge_wins': wins,
        'bridge_wins_all_three_simultaneously': int(simultaneous.sum()),
        'all_mse_points_below_diagonal': bool((bridge_mse < bootstrap_mse).all())
    }
    fig, ax = plt.subplots(figsize=(5.4, 4.5))
    colors = np.where(bridge_mse <= bootstrap_mse / 2, '#b22222', '#999999')
    ax.scatter(
        bootstrap_mse,
        bridge_mse,
        s=wide.index.get_level_values('N').to_numpy() / 8,
        c=colors,
        alpha=0.75,
        edgecolors='none'
    )
    lo, hi = (
        min(bootstrap_mse.min(), bridge_mse.min()) * 0.75,
        max(bootstrap_mse.max(), bridge_mse.max()) * 1.3
    )
    ax.plot([lo, hi], [lo, hi], 'k--', linewidth=1)
    ax.set(
        xscale='log',
        yscale='log',
        xlim=(lo, hi),
        ylim=(lo, hi),
        xlabel='Bootstrap MSE',
        ylabel='Bridge MSE'
    )
    ax.set_aspect('equal', adjustable='box')
    fig.tight_layout()
    output.figure(plt.gcf(), 'ou_mse_comparison')
    output.table(pd.DataFrame({'Bridge lower': wins}).rename_axis('Metric'), 'ou_bias_variance_mse_counts')
    print(f"Median Bootstrap MSE / Bridge MSE: {result['median_mse_ratio_bootstrap_over_bridge']:.2f}")
    print(f"All three simultaneously: {result['bridge_wins_all_three_simultaneously']}/{len(wide)}")
    print(f'Repetitions per filter/configuration: {repetitions}; source: {provenance}')
    return result

def plot_ffr_series(ffr, y, output):
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(ffr['observation_date'], y * 100, color=C_BRIDGE, linewidth=1.3)
    ax.set_ylabel('Federal Funds Rate (%)')
    ax.set_title(f'Monthly Federal Funds Rate, 1989–2013 ({len(y)} observations)')
    plt.tight_layout()
    output.figure(plt.gcf(), 'ffr_series')



def plot_figure3_ffr(y, theta, output, n_intervals=4, n_particles=128, seed=42):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for j in range(n_intervals):
        t = j + np.arange(T_STEPS) * DT
        for ax, fk, color in [(axes[0], OUBootstrap, C_BOOT), (axes[1], OUBridge, C_BRIDGE)]:
            pf = run_filter(
                fk,
                y[j],
                y[j + 1],
                theta=theta,
                n_particles=n_particles,
                store_history=True,
                seed=seed + j
            )
            ax.plot(t, ancestral_paths(pf), color=color, linewidth=0.5, alpha=0.4)
            if fk is OUBridge:
                for t_rs in resampling_times(pf):
                    ax.axvline(j + t_rs, color='#aaaaaa', linewidth=0.8, zorder=0)
            elif j > 0:
                ax.axvline(j, color='#aaaaaa', linewidth=0.8, zorder=0)
    for ax, title in zip(axes, ['Bootstrap PF', 'Bridge PF']):
        ax.plot(np.arange(n_intervals + 1), y[:n_intervals + 1], 'o', color=C_EXACT, ms=4, zorder=5)
        ax.set_title(title)
        ax.set_xlabel('Time (months)')
        ax.set_xlim(0, n_intervals)
    axes[0].set_ylabel('FFR (decimal)')
    fig.suptitle(f'FFR, {n_intervals} first months — N = {n_particles}, θ = θ_init')
    plt.tight_layout()
    output.figure(plt.gcf(), 'ffr_particle_paths')

def plot_variance(diag, N_GRID, output):
    filters = {'Bootstrap PF': (None, C_BOOT), 'Bridge PF': (None, C_BRIDGE)}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, (_, color) in filters.items():
        var_full = [v for v, _ in diag[name]['full']]
        work_short = [v * t for v, t in diag[name]['short']]
        axes[0].plot(N_GRID, var_full, 'o-', color=color, lw=2, label=name)
        axes[1].plot(N_GRID, work_short, 'o-', color=color, lw=2, label=name)
    axes[0].axhline(1.0, color=C_EXACT, ls='--', lw=1, label='PMMH target (Var = 1)')
    axes[0].set_ylabel('$\\mathrm{Var}(\\log \\hat{L})$')
    axes[0].set_title('Full series (300 months)')
    axes[1].set_ylabel('$\\mathrm{Var}(\\log \\hat{L}) \\times$ time (s)')
    axes[1].set_title('First 50 months: efficiency')
    for ax in axes:
        ax.set_xscale('log', base=2)
        ax.set_yscale('log')
        ax.set_xticks(N_GRID, [str(n) for n in N_GRID])
        ax.set_xlabel('Number of particles N')
        ax.legend(frameon=False)
    plt.tight_layout()
    output.figure(plt.gcf(), 'ffr_variance_comparison')
    output.table(
        pd.DataFrame({name: [v for v, _ in diag[name]['full']] for name in filters}, index=N_GRID).rename_axis('N').round(2).T.add_prefix('Var, N = '),
        'ffr_full_variance'
    )



def plot_pmmh_diagnostics(runs, exact_post, BURN_IN, N_CHAINS, output):
    PARAMS = ['θ1', 'θ2', 'θ3']
    per_chain = pd.DataFrame([{'algorithm': name, 'chain': c, 'Acceptance (%)': 100 * run['acc'], 'Time (s)': run['time'], 'ESS min': min((compute_mcmc_ess(run['chain'][BURN_IN:, i]) for i in range(3))), **{f'Mean {p}': m for p, m in zip(PARAMS, run['chain'][BURN_IN:].mean(axis=0))}} for name, chains in runs.items() for c, run in enumerate(chains)])
    formats = {
        'Acceptance (%)': '{:.1f}',
        'Time (s)': '{:.1f}',
        'ESS min': '{:.0f}',
        **{f'Mean {p}': '{:.5f}' for p in PARAMS}
    }
    grouped = per_chain.drop(columns='chain').groupby('algorithm', sort=False)
    summary = pd.DataFrame(
        {col: [f'{fmt.format(m)} ± {fmt.format(sd)}' for m, sd in zip(grouped[col].mean(), grouped[col].std())] for col, fmt in formats.items()},
        index=grouped.mean().index
    )
    output.table(summary, 'pmmh_summary')
    cols = ['Acceptance (%)', 'ESS min'] + [f'Mean {p}' for p in PARAMS]
    names = list(runs)
    colors = [C_EXACT, C_BOOT, C_BRIDGE]
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.8))
    for ax, col in zip(axes, cols):
        data = [per_chain.loc[per_chain['algorithm'] == n, col] for n in names]
        ax.boxplot(data, widths=0.5, showfliers=False)
        for k, (vals, color) in enumerate(zip(data, colors), start=1):
            ax.scatter(
                np.full(len(vals), k) + np.linspace(-0.12, 0.12, len(vals)),
                vals,
                color=color,
                s=16,
                alpha=0.8,
                zorder=3
            )
        ax.set_xticks(range(1, 4), ['Exact', 'Boot.', 'Bridge'])
        ax.set_title(col)
        if col.startswith('Mean'):
            i = PARAMS.index(col.split()[-1])
            ax.axhline(exact_post[:, i].mean(), color=C_EXACT, ls='--', lw=1)
    axes[1].set_yscale('log')
    fig.suptitle(f'Variability across {N_CHAINS} independent chains (dashed: exact posterior mean)')
    plt.tight_layout()
    output.figure(plt.gcf(), 'pmmh_all_diagnostics')
    output.table(per_chain, 'pmmh_per_chain', index=False)
    return per_chain, summary


def plot_pmmh_posteriors(runs, exact_post, BURN_IN, output):
    labels = ['$\\theta_1$ (drift)', '$\\theta_2$ (mean reversion)', '$\\theta_3$ (volatility)']
    boot = runs['Bootstrap PMMH'][0]['chain']
    bridge = runs['Bridge PMMH'][0]['chain']
    fig, axes = plt.subplots(3, 2, figsize=(12, 9))
    for i in range(3):
        lo, hi = np.quantile(exact_post[:, i], [0.025, 0.975])
        dens_exact, edges = np.histogram(exact_post[:, i], bins=30, density=True)
        ax = axes[i, 0]
        ax.axhspan(lo, hi, color='#cccccc', alpha=0.5, label='Exact 95% interval')
        ax.plot(boot[:, i], color=C_BOOT, lw=0.8, alpha=0.8, label='Bootstrap PMMH')
        ax.plot(bridge[:, i], color=C_BRIDGE, lw=0.8, alpha=0.8, label='Bridge PMMH')
        ax.axvline(BURN_IN, color=C_EXACT, ls='--', lw=0.8)
        ax.set_ylabel(labels[i])
        ax = axes[i, 1]
        ax.stairs(dens_exact, edges, color=C_EXACT, ls='--', lw=1.5, label='Exact posterior')
        ax.hist(boot[BURN_IN:, i], bins=edges, density=True, color=C_BOOT, alpha=0.4, label='Bootstrap PMMH')
        ax.hist(bridge[BURN_IN:, i], bins=edges, density=True, color=C_BRIDGE, alpha=0.5, label='Bridge PMMH')
        ax.set_ylim(0, 2.5 * dens_exact.max())
    axes[0, 0].set_title('Traces, chain 1 (dashed: end of burn-in)')
    axes[0, 1].set_title('Posteriors after burn-in')
    axes[0, 0].legend(loc='upper right', frameon=False, fontsize=8)
    axes[0, 1].legend(loc='upper right', frameon=False, fontsize=8)
    axes[2, 0].set_xlabel('MCMC iteration')
    axes[2, 1].set_xlabel('Parameter value')
    plt.tight_layout()
    output.figure(plt.gcf(), 'pmmh_all_posteriors')



def plot_pmmh_selected(runs, exact_post, BURN_IN, per_chain, output):
    def plot_pmmh_parameter(parameter_index):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
        lo, hi = np.quantile(exact_post[:, parameter_index], [0.025, 0.975])
        density, edges = np.histogram(exact_post[:, parameter_index], bins=30, density=True)
        axes[0].axhspan(lo, hi, color='#cccccc', alpha=0.5)
        for name, color in [('Bootstrap PMMH', C_BOOT), ('Bridge PMMH', C_BRIDGE)]:
            chain = runs[name][0]['chain']
            axes[0].plot(chain[:, parameter_index], color=color, linewidth=0.8, alpha=0.8)
            axes[1].hist(chain[BURN_IN:, parameter_index], bins=edges, density=True, color=color, alpha=0.45)
        axes[0].axvline(BURN_IN, color=C_EXACT, linestyle='--', linewidth=0.8)
        axes[1].stairs(density, edges, color=C_EXACT, linestyle='--', linewidth=1.5)
        axes[1].set_ylim(0, 2.5 * density.max())
        axes[0].set(title='Traces, chain 1 (dashed: end of burn-in)', xlabel='MCMC iteration', ylabel=f'$\\theta_{parameter_index + 1}$')
        axes[1].set(title='Posteriors after burn-in', xlabel='Parameter value')
        fig.tight_layout()
        output.figure(plt.gcf(), 'pmmh_volatility_posterior')
    plot_pmmh_parameter(2)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, metric, title in zip(
        axes,
        ['Acceptance (%)', 'ESS min', 'Mean θ3'],
        ['Acceptance (%)', 'ESS min', 'Mean $\\theta_3$']
    ):
        names = list(runs)
        values = [per_chain.loc[per_chain['algorithm'] == name, metric] for name in names]
        ax.boxplot(values, widths=0.5, showfliers=False)
        for position, (sample, color) in enumerate(zip(values, [C_EXACT, C_BOOT, C_BRIDGE]), 1):
            ax.scatter(
                np.full(len(sample), position) + np.linspace(-0.12, 0.12, len(sample)),
                sample,
                color=color,
                s=16,
                alpha=0.8,
                zorder=3
            )
        ax.set_xticks([1, 2, 3], ['Exact', 'Boot.', 'Bridge'])
        ax.set_title(title)
        if metric == 'ESS min':
            ax.set_yscale('log')
        if metric == 'Mean θ3':
            ax.axhline(exact_post[:, 2].mean(), color=C_EXACT, linestyle='--', linewidth=1)
    fig.tight_layout()
    output.figure(plt.gcf(), 'pmmh_selected_diagnostics')
