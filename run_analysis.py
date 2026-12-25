"""Reproduce the pricing experiments, risk results and figures."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from pricing import (Option, black_scholes, black_scholes_greeks,
                     monte_carlo_greeks, price_asian, price_european)
from risk import Portfolio, Position, physical_spots, tail_risk


METHODS = ("plain", "antithetic", "control", "antithetic_control")
LABELS = {
    "plain": "Plain MC",
    "antithetic": "Antithetic",
    "control": "Control variate",
    "antithetic_control": "Antithetic + control",
}
COLOURS = ("#64748b", "#2878b5", "#da753c", "#138477")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def configure_plots():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelcolor": "#334155",
        "axes.edgecolor": "#cbd5e1",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#475569",
        "ytick.color": "#475569",
        "text.color": "#172b40",
        "axes.grid": True,
        "grid.alpha": 0.30,
        "grid.color": "#cbd5e1",
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "legend.frameon": False,
    })


def save_figure(fig, output, filename):
    fig.savefig(output / filename, dpi=170, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def estimate_row(method, result):
    lo, hi = result.confidence_interval
    return {
        "method": method,
        "total_paths": result.paths,
        "pilot_paths": result.pilot_paths,
        "independent_observations": result.observations,
        "price": result.value,
        "standard_error": result.standard_error,
        "ci_lower": lo,
        "ci_upper": hi,
        "control_beta": result.beta,
    }


def european_experiment(option, output, rng):
    rows = []
    for kind in ("call", "put"):
        contract = replace(option, kind=kind)
        benchmark = float(black_scholes(contract))
        # Same seed across methods, so comparisons are reproducible.
        seed = int(rng.integers(0, 2**32))
        for method in METHODS:
            result = price_european(contract, 100_000, seed, method)
            rows.append({"kind": kind, **estimate_row(method, result),
                         "black_scholes": benchmark,
                         "error": result.value - benchmark})
    write_csv(output / "european_prices.csv", rows)
    return rows


def convergence_experiment(option, output, rng):
    """Repeated independent trials; compare empirical RMSE at equal path budgets."""
    sizes = [1_000, 4_000, 16_000, 64_000]
    trials = 48
    benchmark = float(black_scholes(option))
    rows = []
    for n in sizes:
        seeds = rng.integers(0, 2**32, size=trials)
        for method in METHODS:
            estimates = [price_european(option, n, int(seed), method) for seed in seeds]
            errors = np.array([e.value - benchmark for e in estimates])
            standard_errors = np.array([e.standard_error for e in estimates])
            rmse = float(np.sqrt(np.mean(errors**2)))
            coverage = np.mean([e.confidence_interval[0] <= benchmark <= e.confidence_interval[1]
                                for e in estimates])
            rows.append({
                "method": method, "total_paths": n, "trials": trials,
                "bias": float(errors.mean()), "rmse": rmse,
                "mean_standard_error": float(standard_errors.mean()),
                "coverage_95": float(coverage),
            })
    write_csv(output / "convergence.csv", rows)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), layout="constrained",
                                  gridspec_kw={"width_ratios": [1.32, 1]})
    for method, colour in zip(METHODS, COLOURS):
        data = [row for row in rows if row["method"] == method]
        ax.loglog(sizes, [row["rmse"] for row in data], marker="o",
                  lw=2, color=colour, label=LABELS[method])
    base = rows[0]["rmse"]
    ax.loglog(sizes, base * (np.asarray(sizes) / sizes[0])**-0.5,
              ":", color="#1e293b", lw=1.5, label=r"$N^{-1/2}$ reference")
    ax.set(title="Convergence to Black–Scholes", xlabel="Total simulated paths",
           ylabel="RMSE (price units)")
    ax.set_xticks(sizes, [f"{n//1000}k" for n in sizes])
    ax.legend(fontsize=8, loc="best")

    final = [row for row in rows if row["total_paths"] == sizes[-1]]
    bars = ax2.barh([LABELS[r["method"]] for r in final],
                    [r["rmse"] for r in final], color=COLOURS, height=.60)
    ax2.invert_yaxis()
    ax2.set(title=f"Error at {sizes[-1]:,} paths", xlabel="RMSE (price units)")
    ax2.bar_label(bars, fmt="%.4f", padding=4, fontsize=9)
    ax2.set_xlim(0, max(r["rmse"] for r in final) * 1.28)
    fig.suptitle("Monte Carlo efficiency  |  48 independent trials per budget", fontsize=14,
                 fontweight="bold")
    save_figure(fig, output, "convergence.png")
    return rows


def asian_experiment(option, output, rng):
    seed = int(rng.integers(0, 2**32))
    rows = []
    for method in METHODS:
        result = price_asian(option, 52, 60_000, seed, method)
        rows.append(estimate_row(method, result))
    plain_se = rows[0]["standard_error"]
    for row in rows:
        row["squared_se_ratio_to_plain"] = (plain_se / row["standard_error"])**2
    write_csv(output / "asian_prices.csv", rows)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.8), layout="constrained")
    y = np.arange(len(rows))
    for i, (row, colour) in enumerate(zip(rows, COLOURS)):
        ax.errorbar(row["price"], i, xerr=1.96 * row["standard_error"],
                    fmt="o", color=colour, capsize=4, lw=2)
    ax.set_yticks(y, [LABELS[m] for m in METHODS])
    ax.invert_yaxis()
    ax.set(title="Estimated arithmetic Asian price", xlabel="Price with 95% confidence interval")
    ratios = [r["squared_se_ratio_to_plain"] for r in rows]
    ax2.set_xscale("log")
    for i, (ratio, colour) in enumerate(zip(ratios, COLOURS)):
        ax2.hlines(i, 1, ratio, color=colour, lw=3)
        ax2.plot(ratio, i, "o", color=colour, markersize=7)
        ax2.annotate(f"{ratio:.1f}×", (ratio, i), xytext=(7, 0),
                     textcoords="offset points", va="center", fontsize=9)
    ax2.set_yticks(y, [LABELS[m] for m in METHODS])
    ax2.invert_yaxis()
    ax2.set(title="Precision relative to plain MC", xlabel="Squared standard-error ratio (log scale)")
    ax2.set_xlim(0.7, max(ratios) * 3.2)
    fig.suptitle("Path-dependent option  |  52 monitoring dates, 60,000 paths",
                 fontsize=14, fontweight="bold")
    save_figure(fig, output, "asian_pricing.png")
    return rows


def greek_experiment(option, output, rng):
    result = monte_carlo_greeks(option, 300_000, int(rng.integers(0, 2**32)))
    benchmark = black_scholes_greeks(option)
    rows = []
    for name, estimate in result.items():
        rows.append({"greek": name, "monte_carlo": estimate.value,
                     "standard_error": estimate.standard_error,
                     "black_scholes": benchmark[name],
                     "absolute_error": abs(estimate.value - benchmark[name])})
    write_csv(output / "greeks.csv", rows)
    return rows


def risk_experiment(output, rng):
    call = Option(strike=100, maturity=0.5, volatility=0.25)
    put = replace(call, strike=95, kind="put")
    portfolio = Portfolio([Position(call, -100), Position(put, -60)])
    greeks = portfolio.greeks()
    hedge = -greeks["delta"]
    horizon = 10 / 252
    spot = physical_spots(portfolio, horizon, drift=0.06, paths=200_000,
                          seed=int(rng.integers(0, 2**32)))
    unhedged = portfolio.pnl(spot, horizon)
    hedged = portfolio.pnl(spot, horizon, hedge)
    approximate = portfolio.approximate_pnl(spot, horizon, hedge)
    approx_rmse = float(np.sqrt(np.mean((hedged - approximate)**2)))

    rows = []
    for name, pnl in [("unhedged_full", unhedged), ("hedged_full", hedged),
                      ("hedged_delta_gamma_theta", approximate)]:
        for confidence in (0.95, 0.99):
            var, es = tail_risk(pnl, confidence)
            rows.append({"strategy": name, "confidence": confidence,
                         "scenarios": len(spot), "mean_pnl": float(pnl.mean()),
                         "pnl_std": float(pnl.std(ddof=1)),
                         "var": var, "expected_shortfall": es})
    write_csv(output / "risk_metrics.csv", rows)
    write_csv(output / "portfolio_summary.csv", [{
        "initial_value": float(portfolio.value()), **greeks, "hedge_shares": hedge,
        "horizon_trading_days": 10, "physical_drift": 0.06,
        "scenario_volatility": call.volatility, "approximation_rmse": approx_rmse
    }])

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), layout="constrained",
                                  gridspec_kw={"width_ratios": [1.35, 1]})
    # Common bins allow a fair distribution comparison. Plot all scenarios.
    lower, upper = min(unhedged.min(), hedged.min()), max(unhedged.max(), hedged.max())
    bins = np.linspace(lower, upper, 125)
    for pnl, label, colour in [(unhedged, "Unhedged", "#2878b5"),
                               (hedged, "Delta hedged", "#138477")]:
        ax.hist(pnl, bins=bins, density=True, histtype="stepfilled",
                alpha=.28, color=colour, label=label)
        ax.hist(pnl, bins=bins, density=True, histtype="step", color=colour, lw=1.3)
        var, _ = tail_risk(pnl, .99)
        ax.axvline(-var, color=colour, linestyle="--", linewidth=1.5)
    ax.set(title="10-day mark-to-market P&L", xlabel="P&L (currency units)",
           ylabel="Probability density")
    ax.legend(fontsize=9)
    ax.text(.02, .97, "Dashed lines: 99% VaR thresholds", transform=ax.transAxes,
            va="top", fontsize=8, color="#475569")
    x = np.arange(2)
    width = .34
    for i, (name, colour) in enumerate([("unhedged_full", "#2878b5"),
                                         ("hedged_full", "#138477")]):
        r99 = next(r for r in rows if r["strategy"] == name and r["confidence"] == .99)
        bars = ax2.bar(x + (i - .5) * width, [r99["var"], r99["expected_shortfall"]],
                        width, color=colour, label=("Unhedged" if i == 0 else "Delta hedged"))
        ax2.bar_label(bars, fmt="%.0f", padding=3, fontsize=9)
    ax2.set_xticks(x, ["99% VaR", "99% ES"])
    ax2.set_ylim(0, max(r["expected_shortfall"] for r in rows) * 1.22)
    ax2.set(title="Loss in the tail", ylabel="Loss (currency units)")
    ax2.legend(fontsize=9)
    fig.suptitle("Portfolio risk  |  200,000 simulated physical-measure scenarios", fontsize=14, fontweight="bold")
    save_figure(fig, output, "portfolio_risk.png")

    # Instantaneous spot/volatility stress tests, independently of the 10-day model.
    spot_moves = np.array([-.20, -.10, 0.0, .10, .20])
    vol_moves = np.array([-.10, -.05, 0.0, .05, .10])
    stress_rows = []
    matrices = []
    for shares in (0.0, hedge):
        matrix = np.array([portfolio.pnl(call.spot * (1 + spot_moves), 0.0,
                                         shares, vol) for vol in vol_moves])
        matrices.append(matrix)
        for i, vol in enumerate(vol_moves):
            for j, move in enumerate(spot_moves):
                stress_rows.append({"strategy": "unhedged" if shares == 0 else "delta_hedged",
                                    "spot_return": move, "volatility_shift": vol,
                                    "pnl": matrix[i, j]})
    write_csv(output / "stress_test.csv", stress_rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    limit = max(np.abs(m).max() for m in matrices)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    for ax, matrix, label in zip(axes, matrices, ("Unhedged", "Delta hedged")):
        img = ax.imshow(matrix, origin="lower", cmap="RdBu", norm=norm, aspect="auto")
        ax.grid(False)
        ax.set_xticks(range(len(spot_moves)), [f"{s:+.0%}" for s in spot_moves])
        ax.set_yticks(range(len(vol_moves)), [f"{v*100:+.0f}" for v in vol_moves])
        ax.set(title=label, xlabel="Spot return", ylabel="Volatility shift (percentage points)")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix[i, j]
                ax.text(j, i, f"{value:+.0f}", ha="center", va="center", fontsize=9,
                        color="white" if abs(value) > .62 * limit else "#172b40")
    fig.colorbar(img, ax=axes, shrink=.82, label="Instantaneous P&L (currency units)")
    fig.suptitle("Spot and volatility stress test", fontsize=14, fontweight="bold")
    save_figure(fig, output, "stress_test.png")
    return rows, hedge, approx_rmse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "outputs")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    configure_plots()
    option = Option()

    european = european_experiment(option, args.output, rng)
    european_call = next(r for r in european if r["kind"] == "call" and r["method"] == "control")
    print(f"European call: {european_call['price']:.4f} (BS {european_call['black_scholes']:.4f})")

    convergence = convergence_experiment(option, args.output, rng)
    last = {r["method"]: r["rmse"] for r in convergence if r["total_paths"] == 64_000}
    print(f"64,000-path RMSE: plain {last['plain']:.4f}, control {last['control']:.4f}")

    asian = asian_experiment(option, args.output, rng)
    print(f"Asian call (control): {asian[2]['price']:.4f} ± {1.96*asian[2]['standard_error']:.4f}")

    greek_experiment(option, args.output, rng)
    risk, hedge, rmse = risk_experiment(args.output, rng)
    print(f"Static delta hedge: {hedge:.2f} shares; approximation RMSE {rmse:.2f}")
    for r in risk:
        if r["confidence"] == .99:
            print(f"{r['strategy']}: VaR {r['var']:.2f}, ES {r['expected_shortfall']:.2f}")
    print(f"Results saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
