"""Short-horizon risk of a hypothetical single-equity option portfolio."""

from dataclasses import dataclass, replace

import numpy as np

from pricing import Option, black_scholes, black_scholes_greeks


@dataclass(frozen=True)
class Position:
    option: Option
    quantity: float  # signed number of underlying units, not exchange lots

    def __post_init__(self):
        if not np.isfinite(self.quantity):
            raise ValueError("Quantity must be finite.")


class Portfolio:
    def __init__(self, positions):
        self.positions = tuple(positions)
        if not self.positions:
            raise ValueError("Portfolio must contain at least one position.")
        self.market = self.positions[0].option
        # The model assumes one non-dividend-paying underlying.
        for position in self.positions:
            o = position.option
            if (o.spot, o.rate, o.volatility, o.dividend) != (
                    self.market.spot, self.market.rate, self.market.volatility, 0.0):
                raise ValueError("Positions must share spot, rate, volatility and zero dividend.")

    def value(self):
        return sum(p.quantity * black_scholes(p.option) for p in self.positions)

    def greeks(self):
        totals = dict.fromkeys(("delta", "gamma", "vega", "theta"), 0.0)
        for p in self.positions:
            for name, value in black_scholes_greeks(p.option).items():
                totals[name] += p.quantity * value
        return totals

    def revalue(self, spot, horizon, volatility_shift=0.0):
        """Mark every option at new spot, remaining maturity and volatility."""
        if not 0 <= horizon < min(p.option.maturity for p in self.positions):
            raise ValueError("Risk horizon must be non-negative and before all expiries.")
        return sum(
            p.quantity * black_scholes(
                replace(p.option, maturity=p.option.maturity - horizon,
                        volatility=p.option.volatility + volatility_shift),
                spot=spot)
            for p in self.positions
        )

    def pnl(self, spot, horizon, hedge_shares=0.0, volatility_shift=0.0):
        # The static stock hedge is financed at the risk-free rate.
        funding = self.market.spot * np.exp(self.market.rate * horizon)
        hedge_pnl = hedge_shares * (np.asarray(spot) - funding)
        return self.revalue(spot, horizon, volatility_shift) - self.value() + hedge_pnl

    def approximate_pnl(self, spot, horizon, hedge_shares=0.0):
        """Second-order spot expansion plus first-order time decay."""
        greeks = self.greeks()
        ds = np.asarray(spot) - self.market.spot
        funding = self.market.spot * np.exp(self.market.rate * horizon)
        return (greeks["delta"] * ds + 0.5 * greeks["gamma"] * ds**2
                + greeks["theta"] * horizon + hedge_shares * (np.asarray(spot) - funding))


def physical_spots(portfolio, horizon, drift=0.06, paths=200_000, seed=42):
    """Scenario distribution under a specified real-world drift, not pricing drift."""
    if not np.isfinite(drift) or not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("Horizon must be positive and drift finite.")
    if not isinstance(paths, int) or paths < 2:
        raise ValueError("paths must be an integer of at least 2.")
    m = portfolio.market
    z = np.random.default_rng(seed).standard_normal(paths)
    return m.spot * np.exp((drift - 0.5 * m.volatility**2) * horizon
                           + m.volatility * np.sqrt(horizon) * z)


def tail_risk(pnl, confidence=0.99):
    """Empirical VaR and expected shortfall on losses (-P&L).

    VaR is the inverse empirical CDF; ES averages the worst 1-confidence
    probability mass, including a fractional boundary observation if needed.
    """
    losses = -np.asarray(pnl, dtype=float)
    if losses.ndim != 1 or len(losses) < 2 or not np.all(np.isfinite(losses)):
        raise ValueError("P&L must be a finite one-dimensional sample.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between zero and one.")

    ordered = np.sort(losses)[::-1]
    tail_count = round((1 - confidence) * len(ordered), 12)
    full_count = int(np.floor(tail_count))
    fraction = tail_count - full_count
    # Inverse empirical CDF: quantile at ascending rank ceil(confidence*n).
    var = float(np.quantile(losses, confidence, method="inverted_cdf"))
    if tail_count == 0:
        return var, float(ordered[0])
    tail_sum = ordered[:full_count].sum()
    if fraction > 0:
        tail_sum += fraction * ordered[full_count]
    return var, float(tail_sum / tail_count)
