"""Fit the C++ engine's log-variance model to option price snapshots."""

import argparse
from dataclasses import asdict, dataclass, fields
from io import StringIO
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize_scalar

CONTRACT_COLUMNS = ["ticker", "strike", "maturity", "side", "exercise"]

@dataclass(frozen=True)
class Parameters:
    x0: float
    theta: float
    kappa: float
    xi: float
    rho: float


@dataclass(frozen=True)
class Asset:
    ticker: str
    spot: float
    dividend_yield: float
    parameters: Parameters


def price_surface(exe, quotes, assets, rate, paths, seed, *, gamma=0.0, w=None, l=None):
    """Simulate once and price the requested asset, strike, and expiry for each row."""
    exe = Path(exe).resolve(strict=True)
    indices = {asset.ticker: i for i, asset in enumerate(assets)}
    w = np.eye(len(assets)) if w is None else w
    l = np.eye(len(assets)) if l is None else l
    rows = [[len(assets), len(quotes), paths, seed, rate]]
    for asset in assets:
        p = asset.parameters
        rows.append([asset.spot, asset.dividend_yield, p.x0, p.theta, p.kappa, p.xi, p.rho, gamma])
    rows.extend(w)
    rows.extend(l)
    for quote in quotes.itertuples(index=False):
        rows.append([indices[quote.ticker], quote.strike, quote.maturity, quote.side, quote.exercise])

    request = "\n".join(" ".join(map(str, row)) for row in rows) + "\n"
    result = subprocess.run(
        [str(exe), "--price-surface"], input=request, capture_output=True, text=True, timeout=180
    )
    if result.returncode:
        raise RuntimeError(f"Surface pricing failed (exit {result.returncode}): {result.stderr.strip()}")
    prices = pd.read_csv(StringIO(result.stdout))["PRICE"].to_numpy(dtype=float)
    if prices.shape != (len(quotes),) or not np.isfinite(prices).all():
        raise RuntimeError("C++ returned an invalid price surface.")
    return prices


def load_quotes(path):
    quotes = pd.read_csv(path)
    required = {"ticker", "strike", "maturity", "side", "exercise", "bid", "ask"}
    if missing := required.difference(quotes.columns):
        raise ValueError(f"Missing quote columns: {', '.join(sorted(missing))}.")
    if quotes.empty:
        raise ValueError("The quote snapshot is empty.")

    for column in ("ticker", "side", "exercise"):
        quotes[column] = quotes[column].astype("string").str.strip().str.upper()
    numeric = ["strike", "maturity", "bid", "ask"]
    for column in numeric:
        quotes[column] = pd.to_numeric(quotes[column], errors="raise")
    if not np.isfinite(quotes[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Quote strikes, maturities, bids, and asks must be finite.")
    if (quotes[["strike", "maturity"]] <= 0).any().any() or (quotes["bid"] < 0).any():
        raise ValueError("Strikes and maturities must be positive and bids must be nonnegative.")
    if (quotes["ask"] < quotes["bid"]).any() or (quotes["ask"] <= 0).any():
        raise ValueError("Quotes require a positive ask at or above the bid.")
    if quotes["ticker"].isna().any() or quotes["ticker"].eq("").any():
        raise ValueError("All quotes must identify a ticker.")
    if not quotes["side"].isin(["C", "P"]).all() or not quotes["exercise"].isin(["E", "A"]).all():
        raise ValueError("Use C/P for side and E/A for exercise.")
    if "split" not in quotes:
        quotes["split"] = "train"
    quotes["split"] = quotes["split"].astype("string").str.strip().str.lower()
    if not quotes["split"].isin(["train", "test"]).all() or not quotes["split"].eq("train").any():
        raise ValueError("Use train/test for split and include training quotes.")
    if quotes.duplicated(CONTRACT_COLUMNS).any():
        raise ValueError("Each contract must appear only once in the snapshot.")
    return quotes


def mid_and_scale(quotes, spread_floor):
    mid = 0.5 * (quotes["bid"].to_numpy() + quotes["ask"].to_numpy())
    scale = np.maximum(0.5 * (quotes["ask"].to_numpy() - quotes["bid"].to_numpy()), spread_floor)
    return mid, scale


def diagnostics(quotes, prices):
    mid, _ = mid_and_scale(quotes, 0.0)
    bid, ask = quotes["bid"].to_numpy(), quotes["ask"].to_numpy()
    reports = {}
    for split, group in quotes.groupby("split").indices.items():
        reports[split] = {
            "quotes": len(group),
            "price_rmse": float(np.sqrt(np.mean((prices[group] - mid[group]) ** 2))),
            "inside_bid_ask_fraction": float(np.mean((prices[group] >= bid[group]) & (prices[group] <= ask[group]))),
        }
    return reports


def fit_single_asset(args, quotes, ticker, spot, dividend_yield):
    if not np.isfinite([spot, dividend_yield]).all() or spot <= 0:
        raise ValueError("Spot must be positive and both spot and dividend yield must be finite.")
    train = quotes["split"].eq("train").to_numpy()
    if train.sum() < 5 or quotes.loc[train, "maturity"].nunique() < 2 or quotes.loc[train, "strike"].nunique() < 2:
        raise ValueError("Fit at least five training quotes spanning multiple strikes and maturities.")
    mid, scale = mid_and_scale(quotes, args.spread_floor)
    lower = [-9.0, -9.0, 0.05, 0.01, -0.99]
    upper = [0.0, 0.0, 12.0, 3.0, 0.99]
    starts = [[-3.2, -3.0, 1.5, 0.6, -0.5], [-2.6, -3.6, 4.0, 1.1, -0.25]]

    def make_asset(values):
        return Asset(ticker, spot, dividend_yield, Parameters(*map(float, values)))

    def residuals(values):
        prices = price_surface(args.exe, quotes, [make_asset(values)], args.rate, args.paths, args.seed)
        return ((prices - mid) / scale)[train]

    results = [
        least_squares(residuals, start, bounds=(lower, upper), x_scale="jac", diff_step=0.01, max_nfev=60)
        for start in starts
    ]
    best = min(results, key=lambda result: result.cost)
    asset = make_asset(best.x)
    fresh_prices = price_surface(args.exe, quotes, [asset], args.rate, args.validation_paths, args.seed + 1)
    tolerance = 1e-4 * np.subtract(upper, lower)
    near_bound = (best.x - lower <= tolerance) | (upper - best.x <= tolerance)
    return {
        "asset": asdict(asset),
        "risk_free_rate": args.rate,
        "gamma": 0.0,
        "optimizer_success": bool(best.success),
        "optimizer_message": best.message,
        "weighted_train_rmse": float(np.sqrt(np.mean(best.fun ** 2))),
        "parameters_near_bounds": [field.name for field, near in zip(fields(Parameters), near_bound) if near],
        "training_contracts": quotes.loc[train, CONTRACT_COLUMNS].to_dict("records"),
        "fresh_seed_metrics": diagnostics(quotes, fresh_prices),
    }


def synthetic_example(args):
    truth = Asset("SYNTHETIC", 100.0, 0.01, Parameters(-3.4, -2.75, 1.8, 0.85, -0.6))
    quotes = pd.DataFrame(
        [
            (truth.ticker, strike, maturity, "P" if strike < truth.spot else "C", "E",
             "test" if strike in (90, 110) else "train")
            for maturity in (0.13, 0.31, 0.63, 1.0)
            for strike in (85, 90, 95, 100, 105, 110, 115)
        ],
        columns=["ticker", "strike", "maturity", "side", "exercise", "split"],
    )
    mid = price_surface(
        args.exe, quotes, [truth], args.rate, args.target_paths, args.seed + 2
    )
    quotes["bid"] = np.maximum(mid - 0.05, 0.0)
    quotes["ask"] = mid + 0.05
    result = fit_single_asset(args, quotes, truth.ticker, truth.spot, truth.dividend_yield)
    return {"true_parameters": asdict(truth.parameters), **result}


def load_matrix(path, labels):
    matrix = pd.read_csv(path, index_col=0)
    matrix.index = matrix.index.astype(str).str.strip().str.upper()
    matrix.columns = matrix.columns.astype(str).str.strip().str.upper()
    if not matrix.index.is_unique or not matrix.columns.is_unique or set(matrix.index) != set(matrix.columns):
        raise ValueError(f"{path} needs unique, matching ticker labels on both axes.")
    missing = set(labels).difference(matrix.index)
    if missing:
        raise ValueError(f"{path} is missing tickers: {', '.join(sorted(missing))}.")
    matrix = matrix.astype(float)
    if not np.isfinite(matrix.to_numpy()).all():
        raise ValueError(f"{path} contains non-finite matrix entries.")
    return matrix


def fit_basket(args, quotes):
    assets = []
    held_out = set(quotes.loc[quotes["split"].eq("test"), CONTRACT_COLUMNS].itertuples(index=False, name=None))
    for path in args.fits:
        with path.open(encoding="utf-8") as source:
            snapshot = json.load(source)
        if snapshot["risk_free_rate"] != args.rate:
            raise ValueError(f"{path} must use the same risk-free rate as the basket.")
        if any(tuple(contract[column] for column in CONTRACT_COLUMNS) in held_out
               for contract in snapshot["training_contracts"]):
            raise ValueError(f"{path} was trained on a basket holdout contract.")
        fitted = snapshot["asset"]
        assets.append(Asset(fitted["ticker"], fitted["spot"], fitted["dividend_yield"], Parameters(**fitted["parameters"])))
    labels = [asset.ticker for asset in assets]
    if len(set(labels)) != len(labels) or set(labels) != set(quotes["ticker"]):
        raise ValueError("Supply exactly one single-stock fit for each ticker in the quote snapshot.")
    if not quotes.groupby("ticker")["split"].agg(lambda split: {"train", "test"} <= set(split)).all():
        raise ValueError("Basket calibration requires training and held-out quotes for each ticker.")

    weights = load_matrix(args.w, labels)
    w = weights.loc[labels, labels].to_numpy(dtype=float, copy=True)
    if (w < 0.0).any():
        raise ValueError("Network weights must be nonnegative.")
    # Remove edges to assets outside the basket and renormalize the retained rows.
    row_sums = w.sum(axis=1)
    for idx in np.flatnonzero(row_sums == 0.0):
        w[idx, idx] = 1.0
    w /= w.sum(axis=1, keepdims=True)
    if np.allclose(w, np.eye(len(labels))):
        raise ValueError("The basket needs an off-diagonal network edge to fit gamma.")

    cholesky_frame = load_matrix(args.l, labels)
    # Subset the correlation matrix. A submatrix of its Cholesky factor is generally incorrect.
    cholesky = cholesky_frame.loc[cholesky_frame.index, cholesky_frame.index].to_numpy()
    correlation = cholesky @ cholesky.T
    if ((cholesky.diagonal() <= 0.0).any() or not np.allclose(cholesky, np.tril(cholesky))
            or not np.allclose(np.diag(correlation), 1.0)):
        raise ValueError("The L file must contain a Cholesky factor of a correlation matrix.")
    selected = cholesky_frame.index.get_indexer(labels)
    l = np.linalg.cholesky(correlation[np.ix_(selected, selected)])

    mid, scale = mid_and_scale(quotes, args.spread_floor)
    train = quotes["split"].eq("train").to_numpy()

    def evaluate(gamma, paths, seed):
        return price_surface(args.exe, quotes, assets, args.rate, paths, seed, gamma=gamma, w=w, l=l)

    def loss(gamma):
        residuals = ((evaluate(gamma, args.paths, args.seed) - mid) / scale)[train]
        return float(np.mean(residuals ** 2))

    # Compare both endpoints explicitly, including the zero-coupling baseline.
    grid = np.linspace(0.0, args.max_gamma, 9)
    losses = [loss(value) for value in grid]
    best = int(np.argmin(losses))
    refined = minimize_scalar(
        loss, bounds=(grid[max(0, best - 1)], grid[min(len(grid) - 1, best + 1)]),
        method="bounded", options={"xatol": 0.01},
    )
    gamma = float(refined.x if refined.fun < losses[best] else grid[best])
    validation_seed = args.seed + 1
    return {
        "tickers": labels,
        "risk_free_rate": args.rate,
        "shared_gamma": gamma,
        "weighted_train_rmse": float(np.sqrt(min(refined.fun, losses[best]))),
        "fresh_seed_metrics": {
            "gamma_zero": diagnostics(quotes, evaluate(0.0, args.validation_paths, validation_seed)),
            "gamma_fitted": diagnostics(quotes, evaluate(gamma, args.validation_paths, validation_seed)),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True, help="Path to the compiled OptionPricingApp executable.")
    parser.add_argument("--rate", type=float, default=0.04, help="Continuously compounded annual risk-free rate.")
    parser.add_argument("--paths", type=int, default=2048)
    parser.add_argument("--validation-paths", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--spread-floor", type=float, default=0.05, help="Minimum price scale per option share.")
    commands = parser.add_subparsers(dest="command", required=True)
    synthetic = commands.add_parser("synthetic", help="Fit known parameters using independently simulated quotes.")
    synthetic.add_argument("--target-paths", type=int, default=32768)
    single = commands.add_parser("fit", help="Fit a one-ticker option snapshot.")
    single.add_argument("quotes", type=Path)
    single.add_argument("--spot", type=float, required=True)
    single.add_argument("--dividend-yield", type=float, default=0.0)
    basket = commands.add_parser("basket", help="Fit one shared gamma and compare with gamma zero on held-out quotes.")
    basket.add_argument("quotes", type=Path)
    basket.add_argument("--fits", type=Path, nargs="+", required=True)
    basket.add_argument("--w", type=Path, required=True, help="Ticker-labeled CSV of network weights.")
    basket.add_argument("--l", type=Path, required=True, help="Ticker-labeled CSV of the return Cholesky factor.")
    basket.add_argument("--max-gamma", type=float, default=3.0)
    args = parser.parse_args()

    try:
        if not np.isfinite([args.rate, args.spread_floor]).all() or args.spread_floor <= 0:
            raise ValueError("The rate must be finite and the spread floor must be positive.")
        if min(args.paths, args.validation_paths) <= 0 or not -2**31 <= args.seed <= 2**31 - 3:
            raise ValueError("Path counts must be positive and the seed must fit in a signed 32-bit integer.")
        if args.command == "synthetic":
            if args.target_paths <= 0:
                raise ValueError("The synthetic target path count must be positive.")
            result = synthetic_example(args)
        else:
            quotes = load_quotes(args.quotes)
            if args.command == "fit":
                tickers = quotes["ticker"].unique()
                if len(tickers) != 1:
                    raise ValueError("A single-stock fit requires quotes for exactly one ticker.")
                result = fit_single_asset(args, quotes, tickers[0], args.spot, args.dividend_yield)
            else:
                if not np.isfinite(args.max_gamma) or args.max_gamma <= 0:
                    raise ValueError("The maximum gamma must be positive and finite.")
                result = fit_basket(args, quotes)
    except (KeyError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Calibration failed: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
