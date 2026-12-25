import unittest
from dataclasses import replace

import numpy as np

from pricing import Option
from risk import Portfolio, Position, physical_spots, tail_risk


class PortfolioTests(unittest.TestCase):
    def setUp(self):
        call = Option(maturity=.5, volatility=.25)
        self.portfolio = Portfolio([
            Position(call, -100),
            Position(replace(call, strike=95, kind="put"), -60),
        ])

    def test_zero_shock_has_zero_pnl(self):
        self.assertAlmostEqual(self.portfolio.pnl(100, 0), 0.0, places=10)
        self.assertAlmostEqual(self.portfolio.pnl(100, 0, hedge_shares=40), 0.0, places=10)

    def test_delta_hedge_neutralises_local_spot_risk(self):
        hedge = -self.portfolio.greeks()["delta"]
        epsilon = .01
        high = self.portfolio.pnl(100 + epsilon, 0, hedge)
        low = self.portfolio.pnl(100 - epsilon, 0, hedge)
        self.assertAlmostEqual((high - low) / (2*epsilon), 0.0, places=4)

    def test_local_delta_gamma_approximation(self):
        spot = np.array([99.9, 100., 100.1])
        full = self.portfolio.pnl(spot, 0.0)
        approx = self.portfolio.approximate_pnl(spot, 0.0)
        np.testing.assert_allclose(full, approx, atol=.0001)

    def test_volatility_increase_hurts_short_option_portfolio(self):
        self.assertLess(self.portfolio.pnl(100, 0, volatility_shift=.05), 0)

    def test_physical_measure_expected_spot(self):
        h, mu = 10 / 252, .06
        spots = physical_spots(self.portfolio, h, mu, 100_000, seed=101)
        expected = 100 * np.exp(mu*h)
        self.assertLess(abs(spots.mean() - expected), 4*spots.std(ddof=1)/np.sqrt(len(spots)))

    def test_static_hedging_reduces_example_risk(self):
        spots = physical_spots(self.portfolio, 10/252, paths=30_000, seed=987)
        full = self.portfolio.pnl(spots, 10/252)
        hedged = self.portfolio.pnl(spots, 10/252, -self.portfolio.greeks()["delta"])
        self.assertLess(tail_risk(hedged, .99)[1], tail_risk(full, .99)[1])

    def test_invalid_portfolios_and_horizons(self):
        with self.assertRaises(ValueError):
            Portfolio([])
        with self.assertRaises(ValueError):
            Portfolio([Position(Option(), 1), Position(Option(spot=103), 1)])
        with self.assertRaises(ValueError):
            self.portfolio.revalue(100, .5)
        with self.assertRaises(ValueError):
            self.portfolio.revalue(100, .1, volatility_shift=-.25)


class TailRiskTests(unittest.TestCase):
    def test_empirical_var_and_expected_shortfall(self):
        pnl = np.array([-4, -3, -2, -1, 0])
        self.assertEqual(tail_risk(pnl, .6), (2., 3.5))
        var, es = tail_risk(pnl, .7)
        self.assertEqual(var, 3.)
        self.assertAlmostEqual(es, (4 + .5*3)/1.5)

    def test_expected_shortfall_includes_tail_mass_with_ties(self):
        pnl = [-5, -5, -2, 1, 1]
        self.assertEqual(tail_risk(pnl, .8), (5., 5.))

    def test_loss_sign_and_fully_profitable_scenarios(self):
        var, es = tail_risk([1, 2, 3, 4], .75)
        self.assertEqual(var, -2.)
        self.assertEqual(es, -1.)

    def test_risk_input_validation(self):
        for pnl, confidence in (([1], .95), ([1, np.nan], .95), ([1, 2], 1)):
            with self.subTest(pnl=pnl, confidence=confidence), self.assertRaises(ValueError):
                tail_risk(pnl, confidence)


if __name__ == "__main__":
    unittest.main()
