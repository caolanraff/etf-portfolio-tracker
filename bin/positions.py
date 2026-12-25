"""
ETF Position & Average Price Calculator.

Loads a trades Excel file and prints the current net position, weighted-average
entry price, and current market value for each ETF, per portfolio.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.cli.const import MARK_PRICE, STOCK_SPLITS, TICKER_RENAMES
from src.utils.data import get_ticker_data

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def process_stock_splits(df: pd.DataFrame, stock_splits: pd.DataFrame) -> pd.DataFrame:
    """Apply stock splits to trades (same logic as calcs.py)."""
    if stock_splits.empty:
        return df

    unique_tickers = set(df["ticker"].tolist())
    split_tickers = set(stock_splits["ticker"].tolist())
    if not unique_tickers.intersection(split_tickers):
        return df

    for _, row in stock_splits.iterrows():
        mask = (df["ticker"] == row["ticker"]) & (df["date"] <= row["date"])
        df.loc[mask, "quantity"] *= row["ratio"]
        df.loc[mask, "price"] /= row["ratio"]
    return df


def positions_for_trades(trades: pd.DataFrame) -> pd.DataFrame:
    """Return net position and weighted-average buy price per ticker."""
    trades = trades.copy()
    trades["date"] = pd.to_datetime(trades["date"])
    trades["ticker"] = trades["ticker"].replace(TICKER_RENAMES)
    trades = process_stock_splits(trades, pd.DataFrame(STOCK_SPLITS))

    position = trades.groupby("ticker")["quantity"].sum()

    buys = trades[trades["quantity"] > 0].copy()
    buys["notional"] = buys["quantity"] * buys["price"]
    grouped = buys.groupby("ticker").agg(
        total_qty=("quantity", "sum"),
        total_cost=("notional", "sum"),
    )
    grouped["avg_price"] = grouped["total_cost"] / grouped["total_qty"]

    result = pd.DataFrame({"position": position})
    result = result.join(grouped[["avg_price"]], how="left")
    # Use a tolerance instead of exact equality: summing many non-exact decimal
    # trade quantities over time leaves a tiny (~1e-14) floating-point residue
    # even for genuinely closed-out positions.
    result = result[~np.isclose(result["position"], 0, atol=1e-6)]
    return result.sort_index()


def add_market_values(res: pd.DataFrame) -> pd.DataFrame:
    """Fetch the latest market price for each ticker and add a market value column."""
    res = res.copy()
    prices = []
    for ticker in res.index:
        data = get_ticker_data(ticker)[MARK_PRICE]
        prices.append(data.iloc[-1] if not data.empty else float("nan"))
    res["market_price"] = prices
    res["market_value"] = res["position"] * res["market_price"]
    return res


def main() -> None:
    """Print open positions for each portfolio sheet in a trades Excel file."""
    parser = argparse.ArgumentParser()
    parser.add_argument("file", help="path to the trades Excel file")
    args = parser.parse_args()

    sheets = pd.ExcelFile(args.file).sheet_names

    for sheet in sheets:
        data = pd.read_excel(args.file, sheet_name=sheet)
        if len(data) == 0:
            print(f"Tab is empty for {sheet}")
            continue

        print("=" * 60)
        print(f"Portfolio: {sheet}")
        print("=" * 60)
        res = positions_for_trades(data)
        if res.empty:
            print("  (no open positions)")
        else:
            res = add_market_values(res)
            print(res.to_string(float_format=lambda x: f"{x:,.2f}"))
            missing = res[res["market_price"].isna()]
            if not missing.empty:
                tickers = ", ".join(missing.index)
                print(
                    f"  (excluding {tickers} from total market value - no market price available)"
                )
            total_market_value = res["market_value"].sum()
            print(f"Total market value: ${total_market_value:,.2f}")
        print()


if __name__ == "__main__":
    main()
