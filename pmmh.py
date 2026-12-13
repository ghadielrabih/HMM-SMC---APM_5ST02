"""Metropolis--Hastings, PMMH, pilot tuning and MCMC diagnostics."""
from time import perf_counter
import numpy as np
from ou_model import exact_loglik

def log_prior(theta, bounds):
    # Uniform prior on the box `bounds`, up to a constant
    inside = all(lo < v < hi for v, (lo, hi) in zip(theta, bounds))
    return 0.0 if inside else -np.inf


def run_pmmh(loglik_fn, theta_init, prop_cov, bounds, n_iter, rng):
    # Gaussian random-walk Metropolis–Hastings; loglik_fn(theta, rng) can be
    # exact (MH) or an unbiased particle likelihood estimator (PMMH).
    start = perf_counter()
    chol = np.linalg.cholesky(prop_cov)
    theta = np.array(theta_init, dtype=float)
    log_post = loglik_fn(theta, rng) + log_prior(theta, bounds)
    chain = np.empty((n_iter, len(theta)))
    accepted = 0

    for i in range(n_iter):
        prop = theta + chol @ rng.standard_normal(len(theta))
        lp = log_prior(prop, bounds)
        if np.isfinite(lp):
            log_post_prop = loglik_fn(prop, rng) + lp
            if np.log(rng.uniform()) < log_post_prop - log_post:
                theta, log_post = prop, log_post_prop
                accepted += 1
        chain[i] = theta

    return chain, accepted / n_iter, perf_counter() - start


def run_exact_pilot(y, dt_obs, bounds, rng, n_iter=20_000, burn_in=5_000):
    # Exact MH chain: starting point, proposal covariance 2.38²/d · Σ, and reference posterior
    loglik_fn = lambda theta, rng: exact_loglik(y, theta, dt_obs)
    chain, _, _ = run_pmmh(loglik_fn, [0.0, 0.01, 0.002], np.diag([1e-8, 1e-6, 1e-8]),
                           bounds, n_iter, rng)
    post = chain[burn_in:]
    theta_init = post.mean(axis=0)
    prop_cov = (2.38**2 / 3) * np.cov(post.T)
    return theta_init, prop_cov, post


def compute_mcmc_ess(samples, max_lag=250):
    # ESS_MCMC = n / (1 + 2 Σ_{k=1}^{max_lag} R(k))  (Kass et al., 1998 ; truncation at 250, as in the article)
    x = np.asarray(samples, dtype=float) - np.mean(samples)
    n = len(x)
    if np.var(x) == 0.0:
        return 1.0
    f = np.fft.rfft(x, n=2 * n)
    acf = np.fft.irfft(f * np.conjugate(f))[:n]
    acf /= acf[0]
    return n / max(1.0 + 2.0 * acf[1:max_lag + 1].sum(), 1.0)
