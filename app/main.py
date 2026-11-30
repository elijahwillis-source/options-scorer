import urllib.error
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .backtest import backtest_strategy
from .data import get_option_chain
from .llm import explain_backtest, explain_contract
from .scoring import score_contracts

app = FastAPI(title="Options Scorer")

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

DISCLAIMER = (
    "Heuristic screen only (liquidity, spread, theta cost) — not financial advice, "
    "not a predictive or profitability model. Not a licensed advisor."
)


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/recommend")
def recommend(
    ticker: str = Query(..., min_length=1, max_length=10),
    total_budget: float = Query(..., gt=0),
    per_contract_budget: float = Query(..., gt=0),
    option_type: str | None = Query(None, pattern="^(call|put)$"),
    min_days: int = Query(7, ge=0),
    max_days: int = Query(60, ge=1),
):
    ticker = ticker.strip().upper()
    try:
        df = get_option_chain(ticker)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Could not fetch data for {ticker}: {e}")

    if df.empty:
        raise HTTPException(status_code=404, detail=f"No options data found for {ticker}")

    per_contract_budget = min(per_contract_budget, total_budget)
    results = score_contracts(
        df,
        per_contract_budget=per_contract_budget,
        option_type=option_type,
        min_days=min_days,
        max_days=max_days,
    )

    max_contracts = int(total_budget // per_contract_budget) if per_contract_budget else 0

    return {
        "ticker": ticker,
        "total_budget": total_budget,
        "per_contract_budget": per_contract_budget,
        "max_contracts_affordable": max_contracts,
        "disclaimer": DISCLAIMER,
        "results": results,
    }


@app.post("/api/explain")
def explain(contract: dict = Body(...)):
    try:
        text = explain_contract(contract)
    except urllib.error.URLError:
        raise HTTPException(
            status_code=503,
            detail="Local LLM unreachable — is Ollama running? (ollama serve)",
        )
    except KeyError as e:
        raise HTTPException(status_code=400, detail=f"Contract payload missing field: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Explain failed: {e}")
    if not text:
        raise HTTPException(status_code=502, detail="Local LLM returned an empty response")
    return {"explanation": text, "disclaimer": DISCLAIMER}


@app.get("/api/backtest")
def backtest(
    ticker: str = Query(..., min_length=1, max_length=10),
    option_type: str = Query("call", pattern="^(call|put)$"),
    dte: int = Query(30, ge=1, le=365),
    moneyness_pct: float = Query(0.10, ge=0.0, le=0.5),
    lookback_years: int = Query(3, ge=1, le=10),
):
    try:
        result = backtest_strategy(
            ticker.strip().upper(),
            lookback_years=lookback_years,
            dte=dte,
            moneyness_pct=moneyness_pct,
            option_type=option_type,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Backtest failed: {e}")
    return result


@app.post("/api/explain-backtest")
def explain_backtest_route(summary: dict = Body(...)):
    try:
        text = explain_backtest(summary)
    except urllib.error.URLError:
        raise HTTPException(
            status_code=503,
            detail="Local LLM unreachable — is Ollama running? (ollama serve)",
        )
    except KeyError as e:
        raise HTTPException(status_code=400, detail=f"Backtest payload missing field: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Explain failed: {e}")
    if not text:
        raise HTTPException(status_code=502, detail="Local LLM returned an empty response")
    return {"explanation": text, "disclaimer": DISCLAIMER}
