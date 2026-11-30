"""Plain-English narration of an already-scored contract via a local Ollama model.

The LLM never computes or judges anything here — it only explains numbers that
scoring.py already produced. If this fails (model not pulled, Ollama not running),
callers should degrade gracefully rather than block the UI.
"""
import json
import urllib.request

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:7b-instruct"

PROMPT_TEMPLATE = """You are narrating the output of a deterministic options-screening tool. \
You did not compute any of these numbers and must not add new numbers, predictions, or opinions \
about where the stock will go. Explain in plain English, in 100-150 words, what this specific \
contract's numbers mean for someone deciding whether to trade it. Be concrete about the breakeven \
and the move required, and plainly state the main risk. End with one sentence noting this is not \
financial advice.

Contract data:
Ticker: {ticker}
Type: {type}
Strike: ${strike}
Expiration: {expiration} ({days_to_expiry} days away)
Underlying price: ${underlying_price}
Cost per contract: ${contract_cost}
Breakeven price: ${breakeven}
Required move to breakeven: {required_move_pct}%
Delta (≈ probability of finishing in the money): {approx_prob_itm}
Theta (daily time decay, dollars per share): {theta}
Implied volatility: {implied_volatility}
Volume: {volume}, Open interest: {open_interest}
Bid/ask spread: {spread_pct}
Liquidity/spread/theta-cost score: {score}/100
"""


BACKTEST_PROMPT_TEMPLATE = """You are narrating summary statistics from a synthetic options backtest. \
You did not compute any of these numbers and must not invent new ones. Explain in plain English, in \
120-170 words, what these results mean for someone deciding whether this mechanical rule has historically \
worked. If the average P&L and median P&L differ a lot, explicitly explain why that gap exists (a few \
rare huge winners can drag the average up even when most individual trades lose) and what that implies \
about what a single trade is actually likely to feel like. Mention the win rate concretely. End with one \
sentence noting this is a model-based simulation, not real option market history, and not financial advice.

Backtest data:
Ticker: {ticker}
Rule: buy {moneyness_display}% out-of-the-money {option_type}s, {dte} days to expiry, held to expiration
Lookback period: {lookback_years} years
Number of simulated trades: {num_trades}
Win rate: {win_rate_pct}%
Average P&L per trade: {avg_pnl_pct}%
Median P&L per trade: {median_pnl_pct}%
Best trade: {best_pnl_pct}%
Worst trade: {worst_pnl_pct}%
"""


def _call_ollama(prompt: str) -> str:
    payload = {"model": MODEL, "prompt": prompt, "stream": False}
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body.get("response", "").strip()


def explain_contract(contract: dict) -> str:
    return _call_ollama(PROMPT_TEMPLATE.format(**contract))


def explain_backtest(summary: dict) -> str:
    data = dict(summary)
    data["moneyness_display"] = round(data["moneyness_pct"] * 100, 1)
    return _call_ollama(BACKTEST_PROMPT_TEMPLATE.format(**data))
