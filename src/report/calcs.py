"""
Calculations required for report generation.

Author: Caolan Rafferty
Date: 2024-09-06
"""

from datetime import timedelta

import numpy as np
import pandas as pd
import quantstats as qs

from src.cli.const import MARK_PRICE, STOCK_SPLITS, TICKER_RENAMES
from src.utils.data import get_ticker_data
from src.utils.types import DictFrame, Frame, Time


def calculate_entry_price(df: Frame) -> Frame:
    """
    Calculate the average entry price of the open position (average-cost basis).

    Buys update the quantity-weighted average of the shares currently held; sells leave it unchanged.
    Once the position is closed, the next buy starts a fresh average, so shares re-bought after a
    sell-down aren't costed against older, cheaper lots.

    Parameters:
    df (Frame): DataFrame containing transaction data, sorted by date.

    Returns:
    Frame: DataFrame with the date of each buy and the average entry price after it.
    """
    position = 0.0
    average = float("nan")
    rows = []
    for date, quantity, price in zip(df["date"], df["quantity"], df["price"]):
        if quantity > 0:
            if position <= 0:
                average = price
            else:
                average = (average * position + quantity * price) / (
                    position + quantity
                )
            rows.append((date, average))
        position += quantity
    return pd.DataFrame(rows, columns=["date", "average_entry_price"])


def calculate_costs_and_proceeds(ticker: str, df: Frame, end_date: Time) -> Frame:
    """
    Calculate costs and proceeds for a given ticker.

    This function calculates the cumulative quantity, total cost, cumulative cost, total proceeds,
    and cumulative proceeds based on the provided DataFrame.
    It also incorporates the calculation of the average entry price using the 'calculate_entry_price' function.

    Parameters:
    ticker (str): The ticker symbol for which the costs and proceeds are calculated.
    df (Frame): DataFrame containing transaction data.
    end_date (Time): The end date for the calculation period.

    Returns:
    Frame: DataFrame with calculated costs, proceeds, and average entry price.
    """
    date_range = pd.date_range(
        start=df["date"].min(), end=pd.Timestamp(end_date), freq="D"
    )
    res = pd.DataFrame({"date": date_range, "ticker": ticker})
    res = pd.merge(res, df, on=["date", "ticker"], how="outer")
    res = res.fillna({"quantity": 0, "price": 0})

    res["cumulative_quantity"] = res["quantity"].cumsum()
    res["total_cost"] = np.where(res["quantity"] > 0, res["quantity"] * res["price"], 0)
    res["cumulative_cost"] = res["total_cost"].cumsum()
    res["total_proceeds"] = np.where(
        res["quantity"] < 0, res["quantity"] * res["price"], 0
    )
    res["cumulative_proceeds"] = res["total_proceeds"].cumsum()

    entry_price = calculate_entry_price(res)
    res = pd.merge(res, entry_price, on="date", how="left")
    res = res.groupby("ticker").apply(lambda x: x.ffill())

    return res


def process_ticker_renames(df: Frame, renames: dict[str, str]) -> Frame:
    """Replace old tickers with their current symbol, so prices and metrics are fetched under the live ticker."""
    df["ticker"] = df["ticker"].replace(renames)
    return df


def process_stock_splits(df: Frame, stock_splits: Frame) -> Frame:
    """Apply stock splits to the given DataFrame."""
    unique_tickers = set(df["ticker"].to_list())
    split_tickers = set(stock_splits["ticker"].to_list())

    if not unique_tickers.intersection(split_tickers):
        return df

    for _, row in stock_splits.iterrows():
        mask = (df["ticker"] == row["ticker"]) & (df["date"] <= row["date"])
        df.loc[mask, "quantity"] *= row["ratio"]
        df.loc[mask, "price"] /= row["ratio"]

    return df


def _weighted_avg_price(prices: pd.Series, quantities: pd.Series) -> float:
    """Quantity-weighted average price, falling back to a simple mean when quantities net to zero."""
    if quantities.sum() == 0:
        return float(prices.mean())
    return float(np.average(prices, weights=quantities))


def calculate_portfolio_pnl(df: Frame, end_date: Time) -> Frame:
    """
    Calculate the profit and loss (PnL) for a specific portfolio.

    Parameters:
    df (Frame): DataFrame containing transaction data.
    end_date (Time): The end date for the calculation period.

    Returns:
    Frame: DataFrame with calculated portfolio PnL, cost, value, and PnL percentage.
    """
    df["date"] = pd.to_datetime(df["date"])
    # Map renamed tickers first, so trades under the old and new symbol aggregate together
    df = process_ticker_renames(df, TICKER_RENAMES)
    # Aggregate the trades by date, ticker
    df = (
        df.groupby(["date", "ticker"])
        .agg(
            {
                "quantity": "sum",
                "price": lambda x: _weighted_avg_price(x, df.loc[x.index, "quantity"]),
            }
        )
        .reset_index()
    )
    # Handle stock splits
    df = process_stock_splits(df, pd.DataFrame(STOCK_SPLITS))

    max_date = pd.Timestamp(end_date)
    df = df[df["date"] < max_date]
    grouped = df.groupby("ticker")
    result_df = pd.DataFrame()

    # Calculate running cumulative quantity and running average entry price per ticker
    for name, group in grouped:
        tmp_df = calculate_costs_and_proceeds(name, group, end_date)
        result_df = pd.concat([result_df, tmp_df], ignore_index=True)

    # Download the adjusted close price from Yahoo Finance for each ticker and date
    min_date = result_df["date"].min()
    min_date = min_date - timedelta(days=7)
    prices = {}
    for ticker in result_df["ticker"].unique():
        data = get_ticker_data(ticker)
        data = data.loc[min_date:max_date][MARK_PRICE]
        prices[ticker] = data

    # Merge the price data onto the original dataframe. Series.asof raises on a genuinely
    # empty series (rather than returning NaN like it does when there's just no value at or
    # before the date), which happens for a ticker with no sourceable price history at all.
    result_df["market_price"] = result_df.apply(
        lambda row: (
            prices[row["ticker"]].asof(pd.Timestamp(row["date"]))
            if not prices[row["ticker"]].empty
            else float("nan")
        ),
        axis=1,
    )

    # Guard: fail loudly if any held position has a missing price
    held = result_df["cumulative_quantity"] != 0
    missing = result_df[held & result_df["market_price"].isna()]
    if not missing.empty:
        summary = (
            missing.groupby("ticker")["date"]
            .agg(first_missing="min", last_missing="max", days="count")
            .to_string()
        )
        print(f"Missing market price for positions: \n{summary}")

    # Calculate the notional value based on the market price
    result_df["notional_value"] = (
        result_df["cumulative_quantity"] * result_df["market_price"]
    )
    # Calculate PnL
    result_df["unrealised_pnl"] = result_df["cumulative_quantity"] * (
        result_df["market_price"] - result_df["average_entry_price"]
    )
    result_df["realised_pnl"] = np.where(
        result_df["quantity"] < 0,
        abs(result_df["quantity"])
        * (result_df["price"] - result_df["average_entry_price"]),
        0,
    )
    result_df["realised_pnl"] = result_df.groupby("ticker")["realised_pnl"].cumsum()
    result_df["total_pnl"] = result_df["unrealised_pnl"] + result_df["realised_pnl"]
    # Sort the dataframe by date
    result_df = result_df.reset_index()
    result_df = result_df.sort_values(["date", "index"])
    result_df = result_df.drop("index", axis=1)
    # Calculate the PNL per date
    result_df["portfolio_pnl"] = result_df.groupby("date")["total_pnl"].transform("sum")
    # Calculate the portfolio cost (total_cost - total_proceeds)
    result_df["portfolio_cost"] = result_df["cumulative_cost"] + abs(
        result_df["cumulative_proceeds"]
    )
    result_df["portfolio_cost"] = result_df.groupby("date")["portfolio_cost"].transform(
        "sum"
    )
    # Calculate the portfolio value per date
    result_df["portfolio_value"] = result_df.groupby("date")[
        "notional_value"
    ].transform("sum")
    # Calculate the PNL percentage
    result_df["pnl_pct"] = 100 * (
        result_df["portfolio_pnl"] / result_df["portfolio_cost"]
    )

    result_df = result_df.reset_index(drop=True)
    return result_df


def calculate_portfolio_pnl_history(
    path: str, end_date: Time, benchmark: str = ""
) -> DictFrame:
    """
    Calculate the full, since-inception profit and loss (PnL) for every portfolio.

    Unlike `calculate_all_portfolio_pnl`, this doesn't truncate each portfolio to a reporting window, so it's
    suitable as input to a trailing-window calculation (e.g. `calculate_portfolio_risk_metrics`) that needs to
    look back further than the current report's start date.

    Parameters:
    path (str): Path to the Excel file containing portfolio data.
    end_date (Time): The end date for the calculation period.
    benchmark (str): Ticker symbol for the benchmark portfolio. If provided, its history is synthesised far
        enough back to cover a trailing 1-year lookback.

    Returns:
    DictFrame: Dictionary containing each portfolio's full PnL history.
    """
    result_dict = {}
    sheets = pd.ExcelFile(path).sheet_names

    for sheet in sheets:
        data = pd.read_excel(path, sheet_name=sheet)
        if len(data) == 0:
            print(f"Tab is empty for {sheet}")
            continue
        result_dict[sheet] = calculate_portfolio_pnl(data, end_date)

    if benchmark != "":
        start_date = pd.Timestamp(end_date) - timedelta(days=400)
        benchmark_df = build_benchmark_trades(benchmark, start_date, end_date)
        result_dict["Benchmark"] = calculate_portfolio_pnl(benchmark_df, end_date)

    return result_dict


def build_benchmark_trades(benchmark: str, start_date: Time, end_date: Time) -> Frame:
    """
    Synthesise trades for a benchmark ticker: buy 1 share at the end of every month.

    Parameters:
    benchmark (str): Ticker symbol for the benchmark.
    start_date (Time): The start date for the synthesised trade history.
    end_date (Time): The end date for the synthesised trade history.

    Returns:
    Frame: DataFrame of synthesised "buy 1 share" trades on each month-end date in range.
    """
    data = get_ticker_data(benchmark)
    data = data.loc[start_date:end_date][MARK_PRICE]  # type: ignore[misc]
    benchmark_df = pd.DataFrame(
        {
            "date": data.index,
            "ticker": len(data) * [benchmark],
            "price": data.values,
        }
    )
    benchmark_df = benchmark_df[benchmark_df["date"].dt.is_month_end]
    benchmark_df["quantity"] = 1.0
    return benchmark_df


def calculate_all_portfolio_pnl(
    path: str, start_date: Time, end_date: Time, benchmark: str
) -> DictFrame:
    """
    Calculate the profit and loss (PnL) for all portfolios.

    Parameters:
    path (str): Path to the Excel file containing portfolio data.
    start_date (Time): The start date for the calculation period.
    end_date (Time): The end date for the calculation period.
    benchmark (str): Ticker symbol for the benchmark portfolio.

    Returns:
    DictFrame: Dictionary containing calculated PnL data for each portfolio.
    """
    result_dict = {}
    sheets = pd.ExcelFile(path).sheet_names

    for sheet in sheets:
        data = pd.read_excel(path, sheet_name=sheet)
        if len(data) == 0:
            print(f"Tab is empty for {sheet}")
            continue
        res = calculate_portfolio_pnl(data, end_date)
        res = res[(res["date"] >= start_date) & (res["date"] <= end_date)]
        group = res.groupby("ticker")["cumulative_quantity"].sum()
        # Use a tolerance instead of exact equality: summing many non-exact decimal
        # trade quantities over time leaves a tiny (~1e-14) floating-point residue
        # even for genuinely closed-out positions.
        tickers = group[np.isclose(group, 0, atol=1e-6)].index
        res = res[~res["ticker"].isin(tickers)]
        result_dict[sheet] = res

    # add benchmark portfolio
    if benchmark != "":
        benchmark_df = build_benchmark_trades(benchmark, start_date, end_date)
        result_dict["Benchmark"] = calculate_portfolio_pnl(benchmark_df, end_date)

    return result_dict


def calculate_portfolio_risk_metrics(
    df: Frame, end_date: Time, lookback_days: int = 365
) -> dict[str, float]:
    """
    Calculate annualised volatility, Sharpe ratio and max drawdown for a portfolio over a trailing window.

    Uses a trailing `lookback_days` window ending at `end_date` (365 days / 1 year by default), falling
    back to the portfolio's full history if it's younger than that, so the numbers stay stable across
    reports regardless of the report's own timeframe. Daily returns are derived from the same period PnL %
    series used for the performance charts (`pnl_pct_per_date`), which already nets out cash flows via the
    cumulative cost basis.

    Parameters:
    df (Frame): A single portfolio's full, since-inception PnL DataFrame, as produced by `calculate_portfolio_pnl`.
    end_date (Time): The end of the trailing lookback window.
    lookback_days (int): Length of the trailing window in days. Defaults to 365 (1 year).

    Returns:
    dict[str, float]: "Volatility" (annualised %), "Sharpe Ratio", and "Max Drawdown" (%).
    """
    end = pd.Timestamp(end_date)
    start = max(end - timedelta(days=lookback_days), df["date"].min())
    df = df[(df["date"] >= start) & (df["date"] <= end)]

    group = (
        df.groupby("date")
        .agg(
            {"portfolio_pnl": "first", "portfolio_value": "first", "total_cost": "sum"}
        )
        .reset_index()
        .sort_values("date")
        .reset_index(drop=True)
    )
    group.loc[0, "total_cost"] = 0.0
    group["pnl_pct_per_date"] = (
        (group["portfolio_pnl"] - group["portfolio_pnl"].iloc[0])
        / (group["portfolio_value"].iloc[0] + group["total_cost"].cumsum())
        * 100
    )

    daily_returns = group["pnl_pct_per_date"].diff().dropna() / 100
    cumulative_index = 1 + group["pnl_pct_per_date"] / 100

    if daily_returns.std(ddof=1) in (0, None) or pd.isna(daily_returns.std(ddof=1)):
        volatility = 0.0
        sharpe = 0.0
    else:
        volatility = float(qs.stats.volatility(daily_returns).round(4) * 100)
        sharpe = float(qs.stats.sharpe(daily_returns).round(2))

    max_drawdown = float(qs.stats.max_drawdown(cumulative_index) * 100)

    return {
        "Volatility": round(volatility, 2),
        "Sharpe Ratio": sharpe,
        "Max Drawdown": round(max_drawdown, 2),
    }
