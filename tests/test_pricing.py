import unittest
from dataclasses import replace

import numpy as np

from pricing import (Option, black_scholes, black_scholes_greeks,
                     geometric_asian_price, monte_carlo_greeks,
                     price_asian, price_european, terminal_spot)


class BlackScholesTests(unittest.TestCase):
    def test_reference_prices(self):
        option = Option(rate=.05)
        self.assertAlmostEqual(black_scholes(option), 10.450583572, places=7)
        self.assertAlmostEqual(black_scholes(replace(option, kind="put")),
                               5.573526022, places=7)

    def test_put_call_parity_with_dividend(self):
        call = Option(strike=108, maturity=.8, dividend=.02)
        put = replace(call, kind="put")
        theoretical = (call.spot * np.exp(-call.dividend * call.maturity)
                       - call.strike * np.exp(-call.rate * call.maturity))
        self.assertAlmostEqual(black_scholes(call) - black_scholes(put), theoretical, places=10)

    def test_no_arbitrage_bounds_and_vectorisation(self):
        option = Option(dividend=.015)
        spots = np.array([40., 80., 100., 160.])
        calls = black_scholes(option, spot=spots)
        discounted_spot = spots * np.exp(-option.dividend * option.maturity)
        discounted_strike = option.strike * np.exp(-option.rate * option.maturity)
        self.assertTrue(np.all(calls >= np.maximum(discounted_spot - discounted_strike, 0)))
        self.assertTrue(np.all(calls <= discounted_spot))
        self.assertTrue(np.all(np.diff(calls) > 0))

    def test_analytic_greeks_against_finite_differences(self):
        for kind in ("call", "put"):
            with self.subTest(kind=kind):
                o = Option(kind=kind, dividend=.02, maturity=.7)
                ds, dv, dt = .01, .00001, .00001
                base = black_scholes(o)
                high = black_scholes(replace(o, spot=o.spot + ds))
                low = black_scholes(replace(o, spot=o.spot - ds))
                analytic = black_scholes_greeks(o)
                self.assertAlmostEqual(analytic["delta"], (high - low) / (2 * ds), places=6)
                self.assertAlmostEqual(analytic["gamma"], (high - 2*base + low) / ds**2, places=6)
                vega = (black_scholes(replace(o, volatility=o.volatility + dv))
                        - black_scholes(replace(o, volatility=o.volatility - dv))) / (2*dv)
                theta = (black_scholes(replace(o, maturity=o.maturity - dt))
                         - black_scholes(replace(o, maturity=o.maturity + dt))) / (2*dt)
                self.assertAlmostEqual(analytic["vega"], vega, places=6)
                self.assertAlmostEqual(analytic["theta"], theta, places=6)

    def test_invalid_inputs(self):
        for kwargs in ({"spot": -1}, {"strike": 0}, {"maturity": 0},
                       {"volatility": 0}, {"kind": "other"}, {"rate": np.nan}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Option(**kwargs)
        with self.assertRaises(ValueError):
            black_scholes(Option(), spot=np.array([100., 0.]))


class SimulationTests(unittest.TestCase):
    def test_risk_neutral_discounted_martingale(self):
        o = Option(dividend=.013)
        z = np.random.default_rng(42).standard_normal(150_000)
        samples = np.exp(-o.rate * o.maturity) * terminal_spot(o, z)
        expected = o.spot * np.exp(-o.dividend * o.maturity)
        se = samples.std(ddof=1) / np.sqrt(len(samples))
        self.assertLess(abs(samples.mean() - expected), 4*se)

    def test_monte_carlo_agrees_with_benchmark(self):
        for kind in ("call", "put"):
            o = Option(kind=kind, dividend=.01)
            for method in ("plain", "antithetic", "control", "antithetic_control"):
                with self.subTest(kind=kind, method=method):
                    result = price_european(o, 80_000, seed=123, method=method)
                    self.assertLess(abs(result.value - black_scholes(o)), 4 * result.standard_error)

    def test_budget_and_independent_pair_count(self):
        option = Option()
        expected = {
            "plain": (0, 1000), "antithetic": (0, 500),
            "control": (100, 900), "antithetic_control": (100, 450),
        }
        for method, (pilot, observations) in expected.items():
            result = price_european(option, 1000, 1, method)
            self.assertEqual(result.paths, 1000)
            self.assertEqual(result.pilot_paths, pilot)
            self.assertEqual(result.observations, observations)
            self.assertGreater(result.standard_error, 0)

    def test_antithetic_standard_error_matches_pair_means(self):
        o = Option()
        z = np.random.default_rng(123).standard_normal(500)
        pair_means = (np.maximum(terminal_spot(o, z) - o.strike, 0)
                      + np.maximum(terminal_spot(o, -z) - o.strike, 0)) / 2
        pair_means *= np.exp(-o.rate * o.maturity)
        result = price_european(o, 1000, 123, "antithetic")
        self.assertAlmostEqual(result.value, pair_means.mean(), places=12)
        self.assertAlmostEqual(result.standard_error,
                               pair_means.std(ddof=1) / np.sqrt(500), places=12)

    def test_control_reduces_standard_error_at_equal_budget(self):
        o = Option()
        plain = price_european(o, 30_000, 55, "plain")
        controlled = price_european(o, 30_000, 55, "antithetic_control")
        self.assertLess(controlled.standard_error, plain.standard_error / 2)
        self.assertEqual(controlled, price_european(o, 30_000, 55, "antithetic_control"))

    def test_geometric_asian_single_observation_is_european(self):
        for kind in ("call", "put"):
            o = Option(kind=kind, dividend=.01)
            self.assertAlmostEqual(geometric_asian_price(o, 1), black_scholes(o), places=10)
            asian = price_asian(o, 1, 2000, 88, "plain")
            european = price_european(o, 2000, 88, "plain")
            self.assertAlmostEqual(asian.value, european.value, places=10)

    def test_asian_control_reduces_error_and_respects_average_order(self):
        for kind in ("call", "put"):
            o = Option(kind=kind)
            plain = price_asian(o, 12, 12_000, 44, "plain")
            controlled = price_asian(o, 12, 12_000, 44, "control")
            geometric = geometric_asian_price(o, 12)
            self.assertLess(controlled.standard_error, plain.standard_error / 5)
            if kind == "call":
                self.assertGreater(controlled.value, geometric)
            else:
                self.assertLess(controlled.value, geometric)

    def test_monte_carlo_greeks(self):
        o = Option()
        analytic = black_scholes_greeks(o)
        for greek, result in monte_carlo_greeks(o, 120_000, seed=4).items():
            self.assertLess(abs(result.value - analytic[greek]), 4*result.standard_error)

    def test_invalid_simulation_settings(self):
        o = Option()
        for kwargs in ({"method": "bad"}, {"paths": 2},
                       {"paths": 201, "method": "antithetic"},
                       {"paths": 100, "method": "control"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                price_european(o, **kwargs)
        with self.assertRaises(ValueError):
            price_asian(o, monitoring_steps=0)
        with self.assertRaises(ValueError):
            monte_carlo_greeks(o, spot_bump=101)


if __name__ == "__main__":
    unittest.main()
