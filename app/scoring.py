"""Budget-aware, transparent scoring of option contracts.

Scoring is a heuristic screen (liquidity, spread tightness, theta cost efficiency) —
not a predictive or profitability model. Weights are explicit and shown in output.
"""
import math

import pandas as pd

from .greeks import black_scholes_greeks, days_to_years

WEIGHTS = {"liquidity": 0.4, "spread": 0.3, "theta_efficiency": 0.3}


def _normalize(series: pd.Series) -> pd.Series:
    lo, hi = series.min(), series.max()
    if hi == lo:
        return pd.Series([0.5] * len(series), index=series.index)
    return (series - lo) / (hi - lo)


def score_contracts(
    df: pd.DataFrame,
    per_contract_budget: float,
    option_type: str | None = None,
    min_days: int = 7,
    max_days: int = 60,
    moneyness_pct: float = 0.15,
    top_n: int = 5,
) -> list[dict]:
    if df.empty:
        return []

    work = df.copy()
    work["mid"] = (work["bid"] + work["ask"]) / 2
    work["contract_cost"] = work["ask"] * 100  # cost to buy at ask, 1 contract = 100 shares

    work = work[(work["days_to_expiry"] >= min_days) & (work["days_to_expiry"] <= max_days)]
    work = work[work["contract_cost"] <= per_contract_budget]

    underlying = work["underlying_price"].iloc[0] if not work.empty else None
    if underlying:
        lo_strike = underlying * (1 - moneyness_pct)
        hi_strike = underlying * (1 + moneyness_pct)
        work = work[(work["strike"] >= lo_strike) & (work["strike"] <= hi_strike)]

    if option_type:
        work = work[work["option_type"] == option_type]

    if work.empty:
        return []

    # Greeks
    greeks_rows = []
    for _, row in work.iterrows():
        T = days_to_years(row["days_to_expiry"])
        g = black_scholes_greeks(row["underlying_price"], row["strike"], T, row["iv"], row["option_type"])
        greeks_rows.append(g)
    greeks_df = pd.DataFrame(greeks_rows, index=work.index)
    work = pd.concat([work, greeks_df], axis=1)

    # Scoring components
    work["liquidity_raw"] = (work["volume"].fillna(0) + work["open_interest"].fillna(0)).apply(
        lambda x: math.log1p(x)
    )
    work["spread_pct"] = (work["ask"] - work["bid"]) / work["mid"].replace(0, pd.NA)
    work["spread_pct"] = work["spread_pct"].fillna(1.0)
    work["theta_efficiency_raw"] = -work["theta"] / work["mid"].replace(0, pd.NA)
    work["theta_efficiency_raw"] = work["theta_efficiency_raw"].fillna(work["theta_efficiency_raw"].max())

    liquidity_n = _normalize(work["liquidity_raw"])
    spread_n = 1 - _normalize(work["spread_pct"])  # tighter spread -> higher score
    theta_n = 1 - _normalize(work["theta_efficiency_raw"])  # lower daily decay cost -> higher score

    work["score"] = 100 * (
        WEIGHTS["liquidity"] * liquidity_n
        + WEIGHTS["spread"] * spread_n
        + WEIGHTS["theta_efficiency"] * theta_n
    )

    work = work.sort_values("score", ascending=False).head(top_n)

    results = []
    for _, row in work.iterrows():
        if row["option_type"] == "call":
            breakeven = row["strike"] + row["ask"]
            required_move_pct = (breakeven - row["underlying_price"]) / row["underlying_price"]
        else:
            breakeven = row["strike"] - row["ask"]
            required_move_pct = (row["underlying_price"] - breakeven) / row["underlying_price"]

        results.append({
            "contract": row["contractSymbol"],
            "ticker": row["ticker"],
            "type": row["option_type"],
            "strike": round(row["strike"], 2),
            "expiration": row["expiration"],
            "days_to_expiry": int(row["days_to_expiry"]),
            "underlying_price": round(row["underlying_price"], 2),
            "bid": round(row["bid"], 2),
            "ask": round(row["ask"], 2),
            "contract_cost": round(row["contract_cost"], 2),
            "volume": int(row["volume"]) if pd.notna(row["volume"]) else 0,
            "open_interest": int(row["open_interest"]) if pd.notna(row["open_interest"]) else 0,
            "implied_volatility": round(row["iv"], 4),
            "delta": round(row["delta"], 3),
            "theta": round(row["theta"], 3),
            "gamma": round(row["gamma"], 4),
            "vega": round(row["vega"], 3),
            "spread_pct": round(row["spread_pct"], 4),
            "score": round(row["score"], 1),
            "approx_prob_itm": round(abs(row["delta"]), 3),
            "breakeven": round(breakeven, 2),
            "required_move_pct": round(required_move_pct * 100, 2),
        })
    return results
