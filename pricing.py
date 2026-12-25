"""Black-Scholes benchmarks and Monte Carlo estimators for European and Asian options."""

from dataclasses import dataclass, replace
from typing import Callable

import numpy as np
from scipy.special import ndtr


@dataclass(frozen=True)
class Option:
    spot: float = 100.0
    strike: float = 100.0
    maturity: float = 1.0
    rate: float = 0.04
    volatility: float = 0.20
    dividend: float = 0.0
    kind: str = "call"

    def __post_init__(self):
        values = (self.spot, self.strike, self.maturity, self.rate,
                  self.volatility, self.dividend)
        if not np.all(np.isfinite(values)):
            raise ValueError("Option parameters must be finite.")
        if min(self.spot, self.strike, self.maturity, self.volatility) <= 0:
            raise ValueError("Spot, strike, maturity and volatility must be positive.")
        if self.kind not in ("call", "put"):
            raise ValueError("kind must be 'call' or 'put'.")


@dataclass(frozen=True)
class Estimate:
    value: float
    standard_error: float
    paths: int
    observations: int
    pilot_paths: int = 0
    beta: float = 0.0

    @property
    def confidence_interval(self):
        half_width = 1.96 * self.standard_error
        return self.value - half_width, self.value + half_width


def payoff(underlying, strike, kind):
    if kind == "call":
        return np.maximum(underlying - strike, 0.0)
    if kind == "put":
        return np.maximum(strike - underlying, 0.0)
    raise ValueError("Unknown payoff type.")


def _d1_d2(option, spot):
    t, sigma = option.maturity, option.volatility
    d1 = (np.log(spot / option.strike)
          + (option.rate - option.dividend + 0.5 * sigma**2) * t) / (sigma * np.sqrt(t))
    return d1, d1 - sigma * np.sqrt(t)


def black_scholes(option, spot=None):
    """European price per unit; spot may be a scalar or an array."""
    s = np.asarray(option.spot if spot is None else spot, dtype=float)
    if np.any(~np.isfinite(s)) or np.any(s <= 0):
        raise ValueError("Spot must be finite and positive.")
    d1, d2 = _d1_d2(option, s)
    discounted_s = s * np.exp(-option.dividend * option.maturity)
    discounted_k = option.strike * np.exp(-option.rate * option.maturity)
    if option.kind == "call":
        return discounted_s * ndtr(d1) - discounted_k * ndtr(d2)
    return discounted_k * ndtr(-d2) - discounted_s * ndtr(-d1)


def black_scholes_greeks(option):
    """Analytic delta, gamma, vega and calendar-time theta.

    Vega is per unit volatility (1.00); theta is per year of elapsed time.
    """
    s, k, t = option.spot, option.strike, option.maturity
    r, sigma, q = option.rate, option.volatility, option.dividend
    d1, d2 = _d1_d2(option, s)
    density = np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi)
    dq, dr = np.exp(-q * t), np.exp(-r * t)
    common_theta = -s * dq * density * sigma / (2 * np.sqrt(t))
    if option.kind == "call":
        delta = dq * ndtr(d1)
        theta = common_theta - r * k * dr * ndtr(d2) + q * s * dq * ndtr(d1)
    else:
        delta = -dq * ndtr(-d1)
        theta = common_theta + r * k * dr * ndtr(-d2) - q * s * dq * ndtr(-d1)
    return {
        "delta": float(delta),
        "gamma": float(dq * density / (s * sigma * np.sqrt(t))),
        "vega": float(s * dq * density * np.sqrt(t)),
        "theta": float(theta),
    }


def terminal_spot(option, normals):
    """Exact terminal GBM draw under the risk-neutral measure."""
    t = option.maturity
    drift = option.rate - option.dividend - 0.5 * option.volatility**2
    return option.spot * np.exp(drift * t + option.volatility * np.sqrt(t) * normals)


def _european_samples(option, normals):
    s_t = terminal_spot(option, normals)
    discount = np.exp(-option.rate * option.maturity)
    return discount * payoff(s_t, option.strike, option.kind), discount * s_t


def geometric_asian_price(option, monitoring_steps):
    """Exact discrete geometric-average Asian price (excludes time zero)."""
    if not isinstance(monitoring_steps, int) or monitoring_steps < 1:
        raise ValueError("monitoring_steps must be a positive integer.")
    m, t = monitoring_steps, option.maturity
    mean_t = t * (m + 1) / (2 * m)
    var = option.volatility**2 * t * (m + 1) * (2 * m + 1) / (6 * m**2)
    mean = (np.log(option.spot)
            + (option.rate - option.dividend - 0.5 * option.volatility**2) * mean_t)
    expected_g = np.exp(mean + var / 2)
    d2 = (mean - np.log(option.strike)) / np.sqrt(var)
    d1 = d2 + np.sqrt(var)
    if option.kind == "call":
        undiscounted = expected_g * ndtr(d1) - option.strike * ndtr(d2)
    else:
        undiscounted = option.strike * ndtr(-d2) - expected_g * ndtr(-d1)
    return np.exp(-option.rate * t) * undiscounted


def _asian_samples(option, normals):
    m = normals.shape[1]
    dt = option.maturity / m
    increments = ((option.rate - option.dividend - 0.5 * option.volatility**2) * dt
                  + option.volatility * np.sqrt(dt) * normals)
    log_prices = np.log(option.spot) + np.cumsum(increments, axis=1)
    arithmetic = np.exp(log_prices).mean(axis=1)
    geometric = np.exp(log_prices.mean(axis=1))
    discount = np.exp(-option.rate * option.maturity)
    return (discount * payoff(arithmetic, option.strike, option.kind),
            discount * payoff(geometric, option.strike, option.kind))


def _summary(samples, paths, pilot_paths=0, beta=0.0):
    return Estimate(float(samples.mean()),
                    float(samples.std(ddof=1) / np.sqrt(len(samples))),
                    paths, len(samples), pilot_paths, beta)


def _estimate(sampler: Callable, control_mean, paths, seed, method, dimension=None):
    """Independent pilot estimates beta; antithetic pairs are single observations."""
    methods = ("plain", "antithetic", "control", "antithetic_control")
    if method not in methods:
        raise ValueError(f"method must be one of {methods}.")
    if not isinstance(paths, int) or paths < 40:
        raise ValueError("paths must be an integer of at least 40.")
    paired = method in ("antithetic", "antithetic_control")
    controlled = method in ("control", "antithetic_control")
    if paired and paths % 2:
        raise ValueError("Antithetic simulation requires an even path count.")
    if controlled and paths < 200:
        raise ValueError("Control variates require at least 200 paths for the pilot.")
    rng = np.random.default_rng(seed)

    def simulate(n):
        independent = n // 2 if paired else n
        shape = independent if dimension is None else (independent, dimension)
        z = rng.standard_normal(shape)
        target, control = sampler(z)
        if paired:
            other_target, other_control = sampler(-z)
            target = (target + other_target) / 2
            control = (control + other_control) / 2
        return target, control

    # Charge pilot paths to the total budget. Data used to fit beta are not
    # reused in the final estimate, so the control adjustment is unbiased.
    pilot = paths // 10 if controlled else 0
    if paired:
        pilot -= pilot % 2
    beta = 0.0
    if controlled:
        y, x = simulate(pilot)
        centred_x = x - x.mean()
        denominator = centred_x @ centred_x
        if denominator > 0:
            beta = float(centred_x @ (y - y.mean()) / denominator)

    y, x = simulate(paths - pilot)
    return _summary(y - beta * (x - control_mean), paths, pilot, beta)


def price_european(option, paths=100_000, seed=42, method="plain"):
    control_mean = option.spot * np.exp(-option.dividend * option.maturity)
    return _estimate(lambda z: _european_samples(option, z),
                     control_mean, paths, seed, method)


def price_asian(option, monitoring_steps=52, paths=100_000, seed=42, method="control"):
    """Arithmetic-average fixed-strike Asian price using exact discrete GBM."""
    control_mean = geometric_asian_price(option, monitoring_steps)
    return _estimate(lambda z: _asian_samples(option, z),
                     control_mean, paths, seed, method, monitoring_steps)


def monte_carlo_greeks(option, paths=200_000, seed=42,
                       spot_bump=0.5, vol_bump=0.001):
    """Central differences with common random numbers (one draw per row).

    Standard errors measure sampling noise, not finite-difference bias.
    """
    if not isinstance(paths, int) or paths < 2:
        raise ValueError("paths must be an integer of at least 2.")
    if not 0 < spot_bump < option.spot or not 0 < vol_bump < option.volatility:
        raise ValueError("Bumps must be positive and smaller than their base values.")
    z = np.random.default_rng(seed).standard_normal(paths)

    def samples(**changes):
        changed = replace(option, **changes)
        return _european_samples(changed, z)[0]

    base = samples()
    up, down = samples(spot=option.spot + spot_bump), samples(spot=option.spot - spot_bump)
    high = samples(volatility=option.volatility + vol_bump)
    low = samples(volatility=option.volatility - vol_bump)
    return {
        "delta": _summary((up - down) / (2 * spot_bump), paths),
        "gamma": _summary((up - 2 * base + down) / spot_bump**2, paths),
        "vega": _summary((high - low) / (2 * vol_bump), paths),
    }
