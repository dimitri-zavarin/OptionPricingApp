"""Run with OPTION_PRICING_EXE set to a fresh Release build for C++ tests."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
from scipy.stats import norm

from calibrator import Asset, Parameters, fit_basket, price_surface
from data_fetcher import fit_constrained_var


@unittest.skipUnless(os.environ.get("OPTION_PRICING_EXE"), "Set OPTION_PRICING_EXE to the C++ executable.")
class SurfacePricingTests(unittest.TestCase):
    def setUp(self):
        self.exe = os.environ["OPTION_PRICING_EXE"]
        self.rate = 0.04
        self.dividend = 0.02
        self.volatility = 0.2
        log_variance = np.log(self.volatility ** 2)
        self.asset = Asset("TEST", 100.0, self.dividend, Parameters(log_variance, log_variance, 2.0, 0.0, -0.6))

    def test_batched_calls_and_puts_match_black_scholes_at_exact_maturities(self):
        maturities = np.array([1.0, 0.137, 0.51, 0.137, 0.51, 1.0])
        strikes = np.array([105.0, 98.0, 110.0, 98.0, 110.0, 105.0])
        sides = np.array(["P", "C", "P", "P", "C", "C"])
        quotes = pd.DataFrame(dict(ticker="TEST", strike=strikes, maturity=maturities, side=sides, exercise="E"))
        prices = price_surface(self.exe, quotes, [self.asset], self.rate, 32768, 42)

        total_vol = self.volatility * np.sqrt(maturities)
        d1 = (np.log(self.asset.spot / strikes) + (self.rate - self.dividend) * maturities) / total_vol + total_vol / 2
        d2 = d1 - total_vol
        discounted_spot = self.asset.spot * np.exp(-self.dividend * maturities)
        discounted_strike = strikes * np.exp(-self.rate * maturities)
        calls = discounted_spot * norm.cdf(d1) - discounted_strike * norm.cdf(d2)
        puts = discounted_strike * norm.cdf(-d2) - discounted_spot * norm.cdf(-d1)
        np.testing.assert_allclose(prices, np.where(sides == "C", calls, puts), atol=0.25, rtol=0.0)

    def test_american_put_includes_immediate_exercise_at_shorter_expiry(self):
        quotes = pd.DataFrame(dict(ticker="TEST", strike=[200.0, 200.0],
                                   maturity=[0.9, 0.13], side="P", exercise=["E", "A"]))
        asset = Asset("TEST", 100.0, 0.0, Parameters(-30.0, -30.0, 2.0, 0.0, 0.0))
        prices = price_surface(self.exe, quotes, [asset], self.rate, 512, 42)
        self.assertAlmostEqual(prices[0], 200.0 * np.exp(-self.rate * 0.9) - 100.0, places=3)
        self.assertEqual(prices[1], 100.0)

    def test_gamma_transmits_only_along_supplied_edges(self):
        neighbor = Asset("NEIGHBOR", 100.0, 0.02, Parameters(-1.0, -1.0, 2.0, 0.0, 0.0))
        quotes = pd.DataFrame(dict(ticker=["TEST"], strike=100.0, maturity=0.5, side="C", exercise="E"))
        w = np.array([[0.0, 1.0], [0.0, 1.0]])
        assets = [self.asset, neighbor]
        baseline = price_surface(self.exe, quotes, assets, self.rate, 4096, 42, w=w)
        isolated = price_surface(self.exe, quotes, assets, self.rate, 4096, 42, gamma=2.0)
        coupled = price_surface(self.exe, quotes, assets, self.rate, 4096, 42, gamma=2.0, w=w)
        np.testing.assert_array_equal(baseline, isolated)
        self.assertGreater(coupled[0], baseline[0] + 1.0)

    def test_shared_gamma_improves_synthetic_held_out_prices(self):
        neighbor = Asset("NEIGHBOR", 110.0, 0.0, Parameters(-1.5, -1.5, 2.0, 0.0, 0.0))
        assets = [self.asset, neighbor]
        labels = [asset.ticker for asset in assets]
        quotes = pd.DataFrame(
            [(asset.ticker, asset.spot * moneyness, maturity, "C", "E", split)
             for asset in assets
             for maturity in (0.13, 0.5)
             for moneyness, split in ((1.0, "train"), (1.05, "test"))],
            columns=["ticker", "strike", "maturity", "side", "exercise", "split"],
        )
        w = np.array([[0.0, 1.0], [0.0, 1.0]])
        true_gamma = 1.2
        # Use fixed draws to test recovery of the objective's known minimum.
        # The basket report still reprices the held-out strikes on fresh paths.
        mid = price_surface(self.exe, quotes, assets, self.rate, 1024, 42, gamma=true_gamma, w=w)
        quotes["bid"], quotes["ask"] = mid - 0.05, mid + 0.05

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            w_file, l_file = directory / "w.csv", directory / "l.csv"
            pd.DataFrame(w, index=labels, columns=labels).to_csv(w_file)
            pd.DataFrame(np.eye(2), index=labels, columns=labels).to_csv(l_file)
            fits = []
            for asset in assets:
                fit = directory / f"{asset.ticker}.json"
                fit.write_text(json.dumps({
                    "asset": asdict(asset), "risk_free_rate": self.rate, "training_contracts": [],
                }), encoding="utf-8")
                fits.append(fit)
            args = SimpleNamespace(fits=fits, w=w_file, l=l_file, exe=self.exe, rate=self.rate, paths=1024,
                                   validation_paths=4096, seed=42, spread_floor=0.05, max_gamma=3.0)
            result = fit_basket(args, quotes)

        metrics = result["fresh_seed_metrics"]
        self.assertAlmostEqual(result["shared_gamma"], true_gamma, delta=0.02)
        self.assertLess(metrics["gamma_fitted"]["test"]["price_rmse"],
                        metrics["gamma_zero"]["test"]["price_rmse"])


class SpilloverTests(unittest.TestCase):
    def test_constrained_var_uses_changes_and_aligns_mask_by_ticker(self):
        rng = np.random.default_rng(1234)
        source_changes = rng.normal(0.0, 0.01, 80)
        target_changes = np.r_[0.0, 0.6 * source_changes[:-1]]
        iv_levels = pd.DataFrame({"SOURCE": 0.3 + np.cumsum(source_changes),
                                  "TARGET": 0.45 + np.cumsum(target_changes)})
        mask = pd.DataFrame([[1.0, 1.0], [0.0, 1.0]], index=["TARGET", "SOURCE"], columns=["TARGET", "SOURCE"])
        result = fit_constrained_var(iv_levels, mask)
        self.assertAlmostEqual(result.A1[1, 0], 0.6, places=10)
        self.assertEqual(result.A1[0, 1], 0.0)


if __name__ == "__main__":
    unittest.main()
