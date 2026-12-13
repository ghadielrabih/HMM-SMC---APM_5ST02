"""Exact Ornstein--Uhlenbeck model and experiment constants."""
import numpy as np

THETA = (0.0187, 0.2610, 0.0224)
X0, Y = 0.0, 0.15
N = 512
DT = 0.01
T_STEPS = int(round(1.0 / DT))
GUIDE_DT = 0.1
GUIDE_EVERY = round(GUIDE_DT / DT)
guide_ticks = np.append(np.arange(GUIDE_EVERY, T_STEPS - 1, GUIDE_EVERY), T_STEPS - 1)
GUIDE_TIMES = np.append(np.arange(1, 10) * GUIDE_DT, 1.0 - DT)
BOUNDS = [(-1.0, 1.0), (0.0, 1.0), (0.0, 1.0)]
DT_OBS = 1.0
C_BOOT, C_BRIDGE, C_EXACT = "#d95f02", "#1f77b4", "#222222"


def ou_coefficients(dt, theta=THETA):
    # Coefficients (a, b, sd) of the exact transition X_{t+dt} | X_t
    theta1, theta2, theta3 = theta

    a = np.exp(-theta2 * dt)
    b = (theta1 / theta2) * (1 - a)
    sd = theta3 * np.sqrt((1 - a**2) / (2 * theta2))

    return a, b, sd

def ou_logpdf(y, x, dt, theta=THETA):
    # log p_dt(y | x) for the OU process
    a, b, sd = ou_coefficients(dt, theta)

    return (
        -0.5 * np.log(2 * np.pi * sd**2)
        - 0.5 * ((y - a * x - b) / sd)**2
    )

def log_h(t, x, y=Y, theta=THETA):
    # log h_t(x) = log p_{1-t}(y | x) : predictive density of the final observation
    return ou_logpdf(y, x, 1.0 - t, theta)

def log_G_bridge(t, u, x, xp, y=Y, theta=THETA):
    # log G = log h_t(x) - log h_u(xp), with the convention h_0 = 1
    numerator = log_h(t, x, y, theta)

    if u == 0:
        return numerator

    return numerator - log_h(u, xp, y, theta)

def ou_bridge_moments(t, x0, y, theta=THETA, dt_obs=1.0):
    # Exact mean and standard deviation of X_t | X_0 = x0, X_{dt_obs} = y
    a_t, b_t, sd_t = ou_coefficients(t, theta)
    a_r, b_r, sd_r = ou_coefficients(dt_obs - t, theta)
    m_t, v_t = a_t * x0 + b_t, sd_t**2
    cov = a_r * v_t                       # Cov(X_t, X_1)
    var_1 = a_r**2 * v_t + sd_r**2        # Var(X_1)
    mean = m_t + cov / var_1 * (y - (a_r * m_t + b_r))
    sd = np.sqrt(np.maximum(v_t - cov**2 / var_1, 0.0))
    return mean, sd

def exact_loglik(y, theta, dt_obs=1.0):
    # Exact log-likelihood: sum of transition log-densities
    return np.sum(ou_logpdf(y[1:], y[:-1], dt_obs, theta))
