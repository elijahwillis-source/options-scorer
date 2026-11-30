"""Fetch live options chain data from Yahoo Finance via yfinance."""
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf


def get_underlying_price(ticker: str) -> float:
    t = yf.Ticker(ticker)
    price = t.fast_info.get("lastPrice")
    if price is None:
        price = t.history(period="1d")["Close"].iloc[-1]
    return float(price)


def get_option_chain(ticker: str, max_expirations: int = 6) -> pd.DataFrame:
    """Return a combined calls+puts DataFrame across the next `max_expirations` expiries."""
    t = yf.Ticker(ticker)
    expirations = t.options[:max_expirations]
    underlying_price = get_underlying_price(ticker)
    today = datetime.now(timezone.utc).date()

    frames = []
    for exp in expirations:
        chain = t.option_chain(exp)
        exp_date = datetime.strptime(exp, "%Y-%m-%d").date()
        days_to_expiry = (exp_date - today).days
        if days_to_expiry <= 0:
            continue

        calls = chain.calls.copy()
        calls["option_type"] = "call"
        puts = chain.puts.copy()
        puts["option_type"] = "put"

        for df in (calls, puts):
            df["expiration"] = exp
            df["days_to_expiry"] = days_to_expiry
            df["underlying_price"] = underlying_price
            df["ticker"] = ticker

        frames.append(calls)
        frames.append(puts)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.rename(columns={"openInterest": "open_interest", "impliedVolatility": "iv"})
    keep = [
        "contractSymbol", "ticker", "option_type", "strike", "expiration", "days_to_expiry",
        "underlying_price", "bid", "ask", "lastPrice", "volume", "open_interest", "iv",
    ]
    combined = combined[keep].dropna(subset=["bid", "ask", "iv"])
    combined = combined[(combined["bid"] > 0) & (combined["ask"] > 0)]
    return combined.reset_index(drop=True)
