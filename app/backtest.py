"""Synthetic options backtest using free data only.

IMPORTANT LIMITATION: free sources (yfinance included) only expose *current*
option chains, not historical ones. Nobody free provides years of historical
options market prices. So this backtest does NOT replay real historical option
prices. Instead it:
  1. Pulls real historical underlying prices (this part is real data).
  2. At each entry date, prices a hypothetical option via Black-Scholes using
     trailing realized volatility as a stand-in for implied volatility.
  3. Holds to expiration and checks the real payoff against what the
     underlying actually did.

Real implied volatility often diverges sharply from realized volatility
(e.g. around earnings), and this ignores bid/ask spread, liquidity, and early
exit. Treat results as a rough model-based sanity check of a mechanical
"buy X% OTM, Y days out" idea — not evidence of real-world profitability.
"""
import numpy as np
import pandas as pd
import yfinance as yf

from .greeks import black_scholes_price

METHODOLOGY = (
    "Synthetic backtest: entry premium priced via Black-Scholes using trailing realized "
    "volatility as an IV proxy — NOT real historical option market prices (no free source "
    "provides those). Real IV often diverges sharply from realized vol, especially around "
    "earnings, and this ignores bid/ask spread, liquidity, and early exit. This is a rough "
    "model-based sanity check of a mechanical rule, not evidence of real-world profitability."
)


def backtest_strategy(
    ticker: str,
    lookback_years: int = 3,
    dte: int = 30,
    moneyness_pct: float = 0.10,
    option_type: str = "call",
    vol_window: int = 30,
    stride_days: int = 5,
    r: float = 0.045,
) -> dict:
    hist = yf.Ticker(ticker).history(period=f"{lookback_years}y")
    if hist.empty or len(hist) < vol_window + 10:
        raise ValueError(f"Not enough historical data for {ticker}")

    closes = hist["Close"]
    log_ret = np.log(closes / closes.shift(1))
    vol = log_ret.rolling(vol_window).std() * np.sqrt(252)

    dates = closes.index
    n = len(dates)
    trades = []
    i = vol_window

    while i < n:
        entry_date = dates[i]
        entry_price = float(closes.iloc[i])
        sigma = float(vol.iloc[i])

        if pd.isna(sigma) or sigma <= 0:
            i += stride_days
            continue

        target_exit = entry_date + pd.Timedelta(days=dte)
        future = dates[dates >= target_exit]
        if len(future) == 0:
            break  # ran out of history to hold this trade to expiry

        exit_date = future[0]
        exit_price = float(closes.loc[exit_date])

        strike = entry_price * (1 + moneyness_pct) if option_type == "call" else entry_price * (1 - moneyness_pct)
        T = dte / 365
        premium = black_scholes_price(entry_price, strike, T, sigma, option_type, r)

        if premium <= 0.01:
            i += stride_days
            continue

        payoff = max(exit_price - strike, 0) if option_type == "call" else max(strike - exit_price, 0)
        pnl = payoff - premium

        trades.append({
            "entry_date": str(entry_date.date()),
            "exit_date": str(exit_date.date()),
            "entry_price": round(float(entry_price), 2),
            "exit_price": round(float(exit_price), 2),
            "strike": round(float(strike), 2),
            "sigma": round(float(sigma), 4),
            "premium": round(float(premium), 2),
            "payoff": round(float(payoff), 2),
            "pnl_pct": round(float(pnl / premium) * 100, 1),
            "win": bool(pnl > 0),
        })
        i += stride_days

    if not trades:
        raise ValueError("No trades could be generated — try a longer lookback")

    df = pd.DataFrame(trades)
    return {
        "ticker": ticker.upper(),
        "option_type": option_type,
        "dte": dte,
        "moneyness_pct": moneyness_pct,
        "lookback_years": lookback_years,
        "num_trades": int(len(df)),
        "win_rate_pct": round(float(df["win"].mean()) * 100, 1),
        "avg_pnl_pct": round(float(df["pnl_pct"].mean()), 1),
        "median_pnl_pct": round(float(df["pnl_pct"].median()), 1),
        "best_pnl_pct": round(float(df["pnl_pct"].max()), 1),
        "worst_pnl_pct": round(float(df["pnl_pct"].min()), 1),
        "methodology": METHODOLOGY,
        "trades": trades[-20:],  # most recent 20 for inspection
    }
