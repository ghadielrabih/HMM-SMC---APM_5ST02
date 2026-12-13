"""Bootstrap and Bridge filters, with explicit CPU/GPU selection."""
from time import perf_counter

import numpy as np
import particles

from ou_model import (THETA, X0, Y, N, DT, T_STEPS, GUIDE_TIMES,
                      guide_ticks, ou_coefficients, ou_logpdf, log_G_bridge,
                      exact_loglik)

GPU = False
xp = np
to_cpu = np.asarray
MAX_ELEMS = 2**20


def configure_backend(backend="auto"):
    """Select a backend and initialize its stream once per command."""
    global GPU, xp, to_cpu, MAX_ELEMS
    if backend not in {"auto", "cpu", "cuda"}:
        raise ValueError("Backend must be auto, cpu or cuda.")
    GPU, xp, to_cpu, MAX_ELEMS = False, np, np.asarray, 2**20
    if backend != "cpu":
        try:
            import cupy
            if cupy.cuda.runtime.getDeviceCount() < 1:
                raise RuntimeError("No CUDA device is available.")
            cupy.asarray([1.0], dtype=cupy.float64).sum().item()
            GPU, xp, to_cpu, MAX_ELEMS = True, cupy, cupy.asnumpy, 2**24
            cupy.random.seed(0)
        except Exception:
            GPU, xp, to_cpu, MAX_ELEMS = False, np, np.asarray, 2**20
            if backend == "cuda":
                raise
    return backend_details()


def backend_details():
    result = {"backend": "cuda" if GPU else "cpu", "precision": "float64",
              "max_particle_intervals_per_block": MAX_ELEMS}
    if GPU:
        name = xp.cuda.runtime.getDeviceProperties(0)["name"]
        result.update(device=name.decode() if isinstance(name, bytes) else str(name),
                      cupy=xp.__version__)
    return result


class OUBootstrap(particles.FeynmanKac):

    def __init__(self, x0, y, theta=THETA):
        # Initial state, final observation, and OU model parameters
        self.x0 = x0
        self.y = y
        self.theta = theta

        # Exact-transition coefficients over one DT step
        self.a, self.b, self.sd = ou_coefficients(DT, theta)

        # T_STEPS simulation times: t = 0, DT, ..., 1 - DT
        super().__init__(T=T_STEPS)

    def M0(self, N):
        # All particles start at the observed state x0
        return np.full(N, self.x0)

    def M(self, t, xp):
        # Propagation using the exact OU transition
        return self.a * xp + self.b + self.sd * np.random.standard_normal(xp.shape)

    def logG(self, t, xp, x):
        # Potential equals 1 (log = 0), except at the final time t = 1 - DT
        if t < T_STEPS - 1:
            return np.zeros_like(x)

        # Weighting by the transition density to the final observation
        return ou_logpdf(self.y, x, DT, self.theta)

class OUBridge(OUBootstrap):

    def logG(self, t, xp, x):
        # No potential at the initial time
        if t == 0:
            return np.zeros_like(x)

        # Incremental log-potential between (t-1)·DT and t·DT
        return log_G_bridge(t * DT, (t - 1) * DT, x, xp, y=self.y, theta=self.theta)

    def time_to_resample(self, smc):
        # Resampling is allowed only immediately after a guidance time...
        if (smc.t - 1) not in guide_ticks:
            return False

        # ...and only if ESS < N/2
        return super().time_to_resample(smc)

def run_filter(fk_class, x0, y, theta=THETA, n_particles=N, store_history=False, seed=None):
    # Run one filter (Bootstrap or Bridge) over one interval and return its SMC object
    if seed is not None:
        np.random.seed(seed)
    pf = particles.SMC(
        fk=fk_class(x0=x0, y=y, theta=theta),
        N=n_particles,
        ESSrmin=0.5,
        resampling="systematic",
        store_history=store_history,
        collect=None if store_history else "off",   # summaries (rs_flags) only when needed
    )
    pf.run()
    return pf


def ancestral_paths(pf):
    # Ancestral trajectories (T_STEPS, N) of the final particles
    B = pf.hist.compute_trajectories()
    return np.array([np.asarray(X)[b] for X, b in zip(pf.hist.X, B)])


def resampling_times(pf):
    # Physical times of the resampled populations
    return (np.flatnonzero(pf.summaries.rs_flags) - 1) * DT if pf.summaries else []

def repeat_filter_fixed_endpoints(fk_class, n_particles, n_repetitions, seed):
    rng_state = np.random.get_state()
    try:
        np.random.seed(seed)
        return np.array([
            run_filter(
                fk_class, X0, Y, theta=THETA,
                n_particles=n_particles, store_history=False, seed=None,
            ).logLt
            for _ in range(n_repetitions)
        ])
    finally:
        np.random.set_state(rng_state)


def fixed_endpoint_metrics(logliks, exact):
    mean = np.mean(logliks)
    return {
        "Mean": mean,
        "Bias": mean - exact,
        "Variance": np.var(logliks, ddof=1),
        "MSE": np.mean((logliks - exact)**2),
    }

def randn(rng, shape):
    # N(0,1): global CuPy generator on GPU, NumPy `rng` on CPU
    return xp.random.standard_normal(shape) if GPU else rng.standard_normal(shape)


def rand(rng, shape):
    # U(0,1), using the same convention
    return xp.random.random_sample(shape) if GPU else rng.random(shape)


def ou_sample(x, dt, theta, rng):
    # Exact jump of duration dt for all particles
    a, b, sd = ou_coefficients(dt, theta)
    return a * x + b + sd * randn(rng, x.shape)


def bootstrap_pf_rows(x_start, x_end, theta, N, rng, dt_obs=1.0):
    x_end = xp.asarray(x_end)[:, None]
    x = xp.repeat(xp.asarray(x_start)[:, None], N, axis=1)
    t_prev = 0.0
    for t in GUIDE_TIMES * dt_obs:
        x = ou_sample(x, t - t_prev, theta, rng)
        t_prev = t
    log_w = ou_logpdf(x_end, x, dt_obs * DT, theta)
    m = log_w.max(axis=1, keepdims=True)
    return m[:, 0] + xp.log(xp.mean(xp.exp(log_w - m), axis=1))


def systematic_resample_rows(W, rng):
    # Independent systematic resampling for each normalized row of W
    R, N = W.shape
    cdf = xp.cumsum(W, axis=1)
    cdf[:, -1] = 1.0
    u = (rand(rng, (R, 1)) + xp.arange(N)) / N
    offset = xp.arange(R)[:, None]          # offset each row to use a single searchsorted
    idx = xp.searchsorted((cdf + offset).ravel(), (u + offset).ravel()).reshape(R, N) - offset * N
    return xp.minimum(idx, N - 1)


def bridge_pf_rows(x_start, x_end, theta, N, rng, dt_obs=1.0, ess_min=0.5):
    # Bridge PF (Algorithm 1): one row per interval; 10 exact jumps at guidance times
    x_end = xp.asarray(x_end)[:, None]
    x = xp.repeat(xp.asarray(x_start)[:, None], N, axis=1)   # (rows, N)
    log_h_prev = ou_logpdf(x_end, x, dt_obs, theta)     # log h_0(x_0)
    log_z = log_h_prev[:, 0].copy()
    log_w = xp.zeros_like(x)
    t_prev = 0.0

    for k, t in enumerate(GUIDE_TIMES * dt_obs):
        x = ou_sample(x, t - t_prev, theta, rng)
        log_h = ou_logpdf(x_end, x, dt_obs - t, theta)
        log_w += log_h - log_h_prev                     # log G_k = log h_t - log h_{t_prev}
        log_h_prev, t_prev = log_h, t

        # Likelihood increment, then weight normalization (mean 1)
        m = log_w.max(axis=1, keepdims=True)
        w = xp.exp(log_w - m)
        mean_w = w.mean(axis=1, keepdims=True)
        log_z += m[:, 0] + xp.log(mean_w[:, 0])
        log_w -= m + xp.log(mean_w)

        # Adaptive resampling (except at the last time)
        if k < len(GUIDE_TIMES) - 1:
            W = w / (N * mean_w)
            rows = xp.flatnonzero(1.0 / xp.sum(W**2, axis=1) < ess_min * N)
            if rows.size:
                idx = systematic_resample_rows(W[rows], rng)
                x[rows] = x[rows[:, None], idx]
                log_h_prev[rows] = log_h_prev[rows[:, None], idx]
                log_w[rows] = 0.0

    return log_z


def bootstrap_pf(y, theta, N, rng, dt_obs=1.0):
    # log L̂ for a complete series: sum over intervals (y_{k-1} -> y_k)
    return float(bootstrap_pf_rows(y[:-1], y[1:], theta, N, rng, dt_obs).sum())


def bridge_pf(y, theta, N, rng, dt_obs=1.0):
    return float(bridge_pf_rows(y[:-1], y[1:], theta, N, rng, dt_obs).sum())


def repeated_logliks(pf_rows, y, theta, N, Z, rng, dt_obs=1.0, max_elems=None):
    # Z independent log L̂ estimates: repeated series stacked as rows,
    # processed in blocks of at most max_elems particle-intervals (bounded memory)
    T = len(y) - 1
    per_block = max(1, (max_elems or MAX_ELEMS) // (T * N))
    y_dev = xp.asarray(y)
    out = []
    for z0 in range(0, Z, per_block):
        zb = min(per_block, Z - z0)
        log_z = pf_rows(xp.tile(y_dev[:-1], zb), xp.tile(y_dev[1:], zb), theta, N, rng, dt_obs)
        out.append(to_cpu(log_z.reshape(zb, T).sum(axis=1)))
    return np.concatenate(out)


def ess_z(log_z):
    # ESS(z) = (Σ z)² / Σ z²  (scale invariant: calculated in log space)
    w = np.exp(log_z - log_z.max())
    return w.sum()**2 / np.sum(w**2)


def car_z(log_z):
    # CAR(z) = (2 Σ_i c_i - 1) / Z, c_i = sum of the i smallest z values (normalized to sum to 1)
    w = np.sort(np.exp(log_z - log_z.max()))
    c = np.cumsum(w / w.sum())
    return (2 * c.sum() - 1) / len(w)

PF_ROWS = {"Bootstrap": bootstrap_pf_rows, "Bridge": bridge_pf_rows}


def one_experiment(filter_name, y, theta, N, Z, seed):
    # Z filter runs for (series, θ, N) -> the three article metrics and mean runtime
    rng = np.random.default_rng(seed)
    PF_ROWS[filter_name](xp.asarray(y[:2]), xp.asarray(y[1:3]), theta, N, rng)   # warm-up
    start = perf_counter()
    log_z = repeated_logliks(PF_ROWS[filter_name], y, theta, N, Z, rng)
    mean_time = (perf_counter() - start) / Z                                     # Mean(t^{1:Z})
    log_z_exact = exact_loglik(y, theta)
    errors = log_z - log_z_exact
    mse = float(np.mean(errors**2))
    return {"MSE⁻¹": 1 / mse, "ESS": ess_z(log_z),
            "CAR": car_z(log_z), "time (s)": mean_time,
            "Mean": float(log_z.mean()), "Bias": float(errors.mean()),
            "Variance": float(log_z.var(ddof=1)), "MSE": mse, "loglik_samples": log_z}
