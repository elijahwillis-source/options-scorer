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


def explain_contract(contract: dict) -> str:
    prompt = PROMPT_TEMPLATE.format(**contract)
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
