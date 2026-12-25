"""Constant definitions."""

MARK_PRICE = "Close"

# Accent colour used consistently for page titles, table headers, and the title page.
ACCENT_COLOR = "#1F3864"
ACCENT_COLOR_RGB = (31, 56, 100)
# Very light tint of ACCENT_COLOR, used for table zebra striping.
ACCENT_COLOR_TINT = "#EAF0F6"

CHART_PALETTE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]

STOCK_SPLITS = {"ticker": ["SOXX"], "date": ["2024-03-07"], "ratio": [3]}

# Old ticker -> current ticker, for ETFs whose symbol has changed. Applied to trades before
# STOCK_SPLITS, so split entries (and everything downstream) should use the current ticker.
TICKER_RENAMES = {"SPLG": "SPYM"}  # SPDR Portfolio S&P 500, renamed Oct 2025
