"""
====================================================================================
Deep Research & Deep Value Screening Tool
====================================================================================
A two-module quantitative research tool built on the Alpha Vantage REST API and
scikit-learn.

    Module 1 - Single Stock "Headroom" Evaluator
        Traditional value math (Graham Number, PEG, FCF Yield, D/E, a baseline DCF)
        + a statistical anomaly model (Isolation Forest) on the stock's own history
        of P/E and P/S to test whether today's valuation is a *historical* outlier.

    Module 2 - Deep Value ML Screener
        K-Means clustering on fundamental quality features (Current Ratio, ROIC,
        FCF growth, Operating Margin) to separate structurally sound, deeply
        undervalued names from "value traps" (the noise).

--------------------------------------------------------------------------------
IMPORTANT - this is an *analytical* tool, not investment advice. Every formula
below rests on simplifying assumptions (discount rates, growth fades, the use of
current share counts for historical ratios, etc.). Treat the outputs as a
research starting point and tune the assumptions to your own thesis.
--------------------------------------------------------------------------------

Stack : Python 3.9+, requests, pandas, numpy, scikit-learn
Usage : export ALPHAVANTAGE_API_KEY="YOUR_KEY"
        python deep_research_tool.py
====================================================================================
"""

from __future__ import annotations

import os
import re
import json
import time
import math
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Any

import requests
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load environment variables from a local .env file if one exists. This is how the
# API key reaches the program WITHOUT ever being hardcoded into (or committed with)
# the source. dotenv is optional: in CI or a configured shell the variable may
# already be exported, in which case this import simply does nothing.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ====================================================================================
# Small parsing helpers
# ====================================================================================
# Alpha Vantage returns everything as strings and uses the literal token "None"
# (plus occasional "-" / "") for missing values. A single safe coercion routine keeps
# the rest of the code free of defensive boilerplate.
_MISSING_TOKENS = {"none", "-", "", "nan", "n/a", "null"}


def safe_float(value: Any) -> float:
    """Coerce an Alpha Vantage field to float, mapping any missing token to NaN."""
    if value is None:
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text.lower() in _MISSING_TOKENS:
        return np.nan
    try:
        return float(text)
    except (TypeError, ValueError):
        return np.nan


def fmt_money(x: float) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "N/A"
    sign = "-" if x < 0 else ""
    x = abs(x)
    for unit, scale in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if x >= scale:
            return f"{sign}${x / scale:,.2f}{unit}"
    return f"{sign}${x:,.2f}"


def fmt_pct(x: float, digits: int = 1) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "N/A"
    return f"{x * 100:.{digits}f}%"


def fmt_ratio(x: float, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "N/A"
    return f"{x:.{digits}f}"


def smooth_score(upside_fraction: float) -> float:
    """
    Map an 'upside fraction' (e.g. 0.30 == 30% upside to fair value) onto a bounded
    0-100 score. tanh keeps the score smooth and saturating:
        0% upside  -> 50  (priced at fair value)
        big upside -> ~100
        big overvaluation -> ~0
    """
    if upside_fraction is None or math.isnan(upside_fraction):
        return np.nan
    return float(np.clip(50.0 + 50.0 * np.tanh(upside_fraction), 0.0, 100.0))


# ====================================================================================
# Module 1 (part a): Data Ingestion Pipeline
# ====================================================================================
class AlphaVantageClient:
    """
    Thin wrapper over the Alpha Vantage `query` endpoint using the `requests` library.

    Responsibilities:
        * polite rate limiting (free tier is only a few calls/minute & a small daily cap)
        * retry-with-backoff on transient throttling responses
        * optional on-disk caching so re-runs don't burn the daily quota
        * detection of the three Alpha Vantage "soft error" envelopes:
              {"Note": ...}         -> per-minute throttle (worth retrying)
              {"Information": ...}  -> daily cap reached / premium-only endpoint
              {"Error Message": ...}-> bad symbol / parameters (not retryable)
    """

    BASE_URL = "https://www.alphavantage.co/query"

    def __init__(
        self,
        api_key: str,
        rate_limit_pause: float = 15.0,   # seconds between calls (~5 req/min headroom)
        max_retries: int = 3,
        cache_dir: Optional[str] = "av_cache",
        verbose: bool = True,
    ):
        if not api_key:
            raise ValueError("An Alpha Vantage API key is required.")
        self.api_key = api_key
        self.rate_limit_pause = rate_limit_pause
        self.max_retries = max_retries
        self.cache_dir = cache_dir
        self.verbose = verbose
        self._last_call_ts = 0.0
        self._mem_cache: Dict[str, dict] = {}

        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)

    # ---- internal plumbing --------------------------------------------------------
    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[AlphaVantage] {msg}")

    def _cache_key(self, params: Dict[str, str]) -> str:
        relevant = {k: v for k, v in params.items() if k != "apikey"}
        raw = "_".join(f"{k}-{v}" for k, v in sorted(relevant.items()))
        return re.sub(r"[^A-Za-z0-9_\-]", "", raw)

    def _read_disk_cache(self, key: str) -> Optional[dict]:
        if not self.cache_dir:
            return None
        path = os.path.join(self.cache_dir, f"{key}.json")
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    return json.load(fh)
            except (json.JSONDecodeError, OSError):
                return None
        return None

    def _write_disk_cache(self, key: str, payload: dict) -> None:
        if not self.cache_dir:
            return
        path = os.path.join(self.cache_dir, f"{key}.json")
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
        except OSError:
            pass

    def _throttle(self) -> None:
        """Block until at least `rate_limit_pause` seconds have elapsed since last call."""
        elapsed = time.time() - self._last_call_ts
        wait = self.rate_limit_pause - elapsed
        if wait > 0:
            time.sleep(wait)

    def _get(self, params: Dict[str, str]) -> dict:
        """Execute a GET with caching, throttling, and retry/backoff."""
        key = self._cache_key(params)

        # 1) in-memory cache (per process)
        if key in self._mem_cache:
            return self._mem_cache[key]

        # 2) on-disk cache (across runs) -- huge help against the daily quota
        disk = self._read_disk_cache(key)
        if disk is not None:
            self._mem_cache[key] = disk
            self._log(f"cache hit -> {params.get('function')} {params.get('symbol','')}")
            return disk

        params = {**params, "apikey": self.api_key}

        last_exc: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            try:
                resp = requests.get(self.BASE_URL, params=params, timeout=30)
                self._last_call_ts = time.time()
                resp.raise_for_status()
                data = resp.json()
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                backoff = self.rate_limit_pause * attempt
                self._log(f"request error ({exc}); retry {attempt}/{self.max_retries} "
                          f"after {backoff:.0f}s")
                time.sleep(backoff)
                continue

            # ---- inspect Alpha Vantage soft-error envelopes ----
            if "Error Message" in data:
                raise RuntimeError(f"Alpha Vantage error for "
                                   f"{params.get('symbol')}: {data['Error Message']}")

            if "Note" in data:
                # Per-minute throttle -> wait the full window and retry.
                backoff = max(self.rate_limit_pause, 60) * attempt
                self._log(f"rate-limited (Note); backing off {backoff:.0f}s "
                          f"[{attempt}/{self.max_retries}]")
                time.sleep(backoff)
                continue

            if "Information" in data:
                # Usually the daily cap or a premium-only endpoint. Retrying won't help.
                raise RuntimeError(
                    f"Alpha Vantage refused the request (likely daily cap reached or a "
                    f"premium endpoint): {data['Information']}"
                )

            # success
            self._mem_cache[key] = data
            self._write_disk_cache(key, data)
            return data

        raise RuntimeError(
            f"Failed to fetch {params.get('function')} for {params.get('symbol')} "
            f"after {self.max_retries} attempts (last error: {last_exc})."
        )

    # ---- public endpoints ---------------------------------------------------------
    def get_overview(self, symbol: str) -> dict:
        return self._get({"function": "OVERVIEW", "symbol": symbol})

    def get_income_statement(self, symbol: str) -> dict:
        return self._get({"function": "INCOME_STATEMENT", "symbol": symbol})

    def get_balance_sheet(self, symbol: str) -> dict:
        return self._get({"function": "BALANCE_SHEET", "symbol": symbol})

    def get_cash_flow(self, symbol: str) -> dict:
        return self._get({"function": "CASH_FLOW", "symbol": symbol})

    def get_time_series_daily(self, symbol: str, outputsize: str = "full") -> dict:
        # NOTE: TIME_SERIES_DAILY (unadjusted) is free; the *adjusted* variant is now
        # premium. We therefore use raw close prices. For long-horizon valuation work
        # split/dividend adjustment would be preferable but is intentionally omitted.
        return self._get({
            "function": "TIME_SERIES_DAILY",
            "symbol": symbol,
            "outputsize": outputsize,
        })


# ====================================================================================
# Container for a single-stock evaluation result
# ====================================================================================
@dataclass
class StockEvaluation:
    ticker: str
    price: float = np.nan
    market_cap: float = np.nan

    # traditional value metrics
    eps: float = np.nan
    book_value_per_share: float = np.nan
    graham_number: float = np.nan
    peg_ratio: float = np.nan
    fcf_yield: float = np.nan
    debt_to_equity: float = np.nan
    dcf_value_per_share: float = np.nan
    dcf_detail: Dict[str, Any] = field(default_factory=dict)

    # statistical / "AI" valuation anomaly
    anomaly_detail: Dict[str, Any] = field(default_factory=dict)

    # composite
    headroom_score: float = np.nan
    score_breakdown: Dict[str, float] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


# ====================================================================================
# The main object-oriented orchestrator
# ====================================================================================
class DeepResearchTool:
    """
    Orchestrates data ingestion, the single-stock 'Headroom' evaluation, and the
    K-Means deep-value screener.
    """

    def __init__(self, api_key: str, **client_kwargs):
        self.client = AlphaVantageClient(api_key, **client_kwargs)

        # ---- valuation assumptions (tune these to your own thesis) ----------------
        self.dcf_forecast_years = 5        # explicit forecast horizon
        self.dcf_terminal_growth = 0.025   # perpetuity growth (~long-run GDP/inflation)
        self.dcf_default_discount = 0.10   # fallback discount rate if CAPM unusable
        self.risk_free_rate = 0.043        # CAPM input: ~current 10y treasury proxy
        self.equity_risk_premium = 0.05    # CAPM input: assumed market premium
        self.dcf_stage1_growth_cap = 0.15  # clamp historical FCF CAGR to something sane

        # ---- anomaly-model parameters ---------------------------------------------
        # contamination = expected fraction of outliers. 'auto' lets sklearn infer it;
        # a fixed value (e.g. 0.05) makes "the most extreme ~5% of days" the anomalies.
        self.iso_contamination: Any = "auto"
        self.iso_n_estimators = 200
        self.iso_random_state = 42

        # ---- headroom score weights (heuristic, must sum to 1.0) -------------------
        # The valuation-percentile term is the "statistical/AI" contribution.
        self.score_weights = {
            "graham": 0.20,        # cheapness vs Graham Number
            "dcf": 0.30,           # cheapness vs DCF intrinsic value
            "fcf_yield": 0.20,     # cash generation relative to price
            "valuation_pctile": 0.30,  # how cheap today is vs the stock's OWN history
        }

    # --------------------------------------------------------------------------------
    #  TRADITIONAL VALUE MATH
    # --------------------------------------------------------------------------------
    @staticmethod
    def graham_number(eps: float, book_value_per_share: float) -> float:
        """
        Benjamin Graham's rough fair-value ceiling for a defensive stock:

            Graham Number = sqrt(22.5 * EPS * BookValuePerShare)

        The 22.5 encodes Graham's rule of thumb that P/E * P/B should not exceed
        15 * 1.5. Only defined for positive earnings and positive book value, so we
        return NaN otherwise (the formula is meaningless for a loss-maker).
        """
        if any(v is None or math.isnan(v) for v in (eps, book_value_per_share)):
            return np.nan
        if eps <= 0 or book_value_per_share <= 0:
            return np.nan
        return math.sqrt(22.5 * eps * book_value_per_share)

    def _latest_report(self, reports: List[dict]) -> dict:
        """Return the most recent report dict (Alpha Vantage lists newest first)."""
        return reports[0] if reports else {}

    def _total_debt(self, balance: dict) -> float:
        """Prefer the consolidated debt figure; fall back to short+long term debt."""
        total = safe_float(balance.get("shortLongTermDebtTotal"))
        if not math.isnan(total):
            return total
        short = safe_float(balance.get("shortTermDebt"))
        long_ = safe_float(balance.get("longTermDebt"))
        parts = [v for v in (short, long_) if not math.isnan(v)]
        return float(sum(parts)) if parts else np.nan

    def free_cash_flow(self, cashflow_report: dict) -> float:
        """
        FCF = Operating Cash Flow - Capital Expenditures.
        Alpha Vantage reports capitalExpenditures as a positive outflow, so we subtract.
        """
        ocf = safe_float(cashflow_report.get("operatingCashflow"))
        capex = safe_float(cashflow_report.get("capitalExpenditures"))
        if math.isnan(ocf):
            return np.nan
        capex = 0.0 if math.isnan(capex) else capex
        return ocf - capex

    # --------------------------------------------------------------------------------
    #  DISCOUNTED CASH FLOW (baseline, two-stage with linear growth fade)
    # --------------------------------------------------------------------------------
    def _estimate_discount_rate(self, overview: dict) -> float:
        """
        Cost-of-equity via CAPM as a *simplified* discount rate (NOT a full WACC):

            r = risk_free + beta * equity_risk_premium

        Clamped to a defensible band; falls back to a flat default if beta is missing.
        """
        beta = safe_float(overview.get("Beta"))
        if math.isnan(beta) or beta <= 0:
            return self.dcf_default_discount
        capm = self.risk_free_rate + beta * self.equity_risk_premium
        return float(np.clip(capm, 0.06, 0.15))

    def _estimate_stage1_growth(self, cashflow: dict) -> float:
        """
        Estimate near-term FCF growth from the historical annual FCF CAGR, clamped to
        a sane non-negative band. Falls back to a conservative 5% if uncomputable.
        """
        reports = cashflow.get("annualReports", [])
        fcfs = [self.free_cash_flow(r) for r in reports]
        fcfs = [f for f in fcfs if not math.isnan(f)]
        # Alpha Vantage lists newest-first; reverse to oldest -> newest.
        fcfs = list(reversed(fcfs))
        if len(fcfs) >= 2 and fcfs[0] > 0 and fcfs[-1] > 0:
            years = len(fcfs) - 1
            cagr = (fcfs[-1] / fcfs[0]) ** (1.0 / years) - 1.0
            return float(np.clip(cagr, 0.0, self.dcf_stage1_growth_cap))
        return 0.05

    def discounted_cash_flow(self, overview: dict, balance: dict,
                             cashflow: dict) -> Dict[str, Any]:
        """
        A transparent baseline DCF:
            1. Base FCF (FCF0) = latest annual Operating CF - CapEx.
            2. Grow FCF for `forecast_years`, fading linearly from a stage-1 growth
               rate down to the terminal rate (an H-model-style taper).
            3. Terminal value via Gordon Growth: FCF_N*(1+g_t)/(r - g_t).
            4. Enterprise Value = PV(explicit FCFs) + PV(terminal value).
            5. Equity Value = EV - Net Debt (Total Debt - Cash).
            6. Per-share intrinsic value = Equity Value / shares outstanding.

        Returns a dict with the per-share value plus the working components so the
        dashboard can show its work. Returns NaN value if FCF0 <= 0 (a DCF on
        negative cash flow is not meaningful).
        """
        latest_cf = self._latest_report(cashflow.get("annualReports", []))
        fcf0 = self.free_cash_flow(latest_cf)

        detail: Dict[str, Any] = {"base_fcf": fcf0}

        if math.isnan(fcf0) or fcf0 <= 0:
            detail["reason"] = "Base free cash flow is non-positive; DCF not meaningful."
            detail["value_per_share"] = np.nan
            return detail

        r = self._estimate_discount_rate(overview)
        g1 = self._estimate_stage1_growth(cashflow)
        g_term = self.dcf_terminal_growth
        n = self.dcf_forecast_years

        if r <= g_term:
            detail["reason"] = "Discount rate <= terminal growth; terminal value undefined."
            detail["value_per_share"] = np.nan
            return detail

        # Project FCFs with a linear growth fade from g1 (year 1) to g_term (year n).
        pv_explicit = 0.0
        fcf = fcf0
        projected = []
        for i in range(1, n + 1):
            g_i = g1 + (g_term - g1) * (i - 1) / max(n - 1, 1)
            fcf = fcf * (1.0 + g_i)
            pv = fcf / (1.0 + r) ** i
            pv_explicit += pv
            projected.append({"year": i, "growth": g_i, "fcf": fcf, "pv": pv})

        terminal_value = fcf * (1.0 + g_term) / (r - g_term)
        pv_terminal = terminal_value / (1.0 + r) ** n

        enterprise_value = pv_explicit + pv_terminal

        total_debt = self._total_debt(balance)
        cash = safe_float(balance.get("cashAndShortTermInvestments"))
        if math.isnan(cash):
            cash = safe_float(balance.get("cashAndCashEquivalentsAtCarryingValue"))
        net_debt = (0.0 if math.isnan(total_debt) else total_debt) - \
                   (0.0 if math.isnan(cash) else cash)

        equity_value = enterprise_value - net_debt
        shares = safe_float(overview.get("SharesOutstanding"))
        value_per_share = equity_value / shares if (shares and not math.isnan(shares)
                                                    and shares > 0) else np.nan

        detail.update({
            "discount_rate": r,
            "stage1_growth": g1,
            "terminal_growth": g_term,
            "forecast_years": n,
            "pv_explicit": pv_explicit,
            "terminal_value": terminal_value,
            "pv_terminal": pv_terminal,
            "enterprise_value": enterprise_value,
            "net_debt": net_debt,
            "equity_value": equity_value,
            "shares_outstanding": shares,
            "value_per_share": value_per_share,
            "projected": projected,
        })
        return detail

    # --------------------------------------------------------------------------------
    #  STATISTICAL VALUATION ANOMALY  (Isolation Forest on historical P/E & P/S)
    # --------------------------------------------------------------------------------
    def _build_valuation_timeseries(self, ticker: str, income: dict,
                                    overview: dict, price_series: dict) -> pd.DataFrame:
        """
        Reconstruct a daily time series of TTM P/E and P/S.

        Method (vectorized with pandas merge_asof):
            * Daily close prices from TIME_SERIES_DAILY.
            * Quarterly net income & revenue -> rolling 4-quarter (TTM) sums.
            * Align each trading day to the most recently *reported* TTM figures.
            * P/E = price / TTM-EPS ;  P/S = market_cap / TTM-revenue.

        KNOWN LIMITATION: historical share counts are not available on the free tier,
        so the *current* SharesOutstanding is used across the whole series. This biases
        older EPS/market-cap slightly but is adequate for relative outlier detection.
        """
        # --- price frame ---
        ts_key = next((k for k in price_series if "Time Series" in k), None)
        if ts_key is None:
            return pd.DataFrame()
        px = pd.DataFrame(price_series[ts_key]).T
        px.index = pd.to_datetime(px.index)
        px = px.sort_index()
        px["price"] = px["4. close"].apply(safe_float)
        px = px[["price"]].dropna()
        if px.empty:
            return pd.DataFrame()

        # --- quarterly fundamentals -> TTM ---
        q = income.get("quarterlyReports", [])
        if not q:
            return pd.DataFrame()
        fund = pd.DataFrame({
            "date": [pd.to_datetime(r.get("fiscalDateEnding")) for r in q],
            "net_income": [safe_float(r.get("netIncome")) for r in q],
            "revenue": [safe_float(r.get("totalRevenue")) for r in q],
        }).dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

        # Trailing-twelve-month sums (need >= 4 quarters of history).
        fund["ttm_net_income"] = fund["net_income"].rolling(4).sum()
        fund["ttm_revenue"] = fund["revenue"].rolling(4).sum()
        fund = fund.dropna(subset=["ttm_net_income", "ttm_revenue"])
        if fund.empty:
            return pd.DataFrame()

        shares = safe_float(overview.get("SharesOutstanding"))
        if math.isnan(shares) or shares <= 0:
            return pd.DataFrame()
        fund["ttm_eps"] = fund["ttm_net_income"] / shares

        # --- as-of join: each price row picks up the latest reported TTM figures ---
        px = px.reset_index().rename(columns={"index": "date"})
        merged = pd.merge_asof(
            px.sort_values("date"),
            fund[["date", "ttm_eps", "ttm_revenue"]].sort_values("date"),
            on="date", direction="backward",
        ).dropna(subset=["ttm_eps", "ttm_revenue"])

        merged["market_cap"] = merged["price"] * shares
        # Guard against non-positive denominators (loss-making quarters etc.).
        merged = merged[(merged["ttm_eps"] > 0) & (merged["ttm_revenue"] > 0)]
        if merged.empty:
            return pd.DataFrame()

        merged["pe"] = merged["price"] / merged["ttm_eps"]
        merged["ps"] = merged["market_cap"] / merged["ttm_revenue"]

        # Strip non-finite rows the model can't consume.
        merged = merged.replace([np.inf, -np.inf], np.nan).dropna(subset=["pe", "ps"])
        return merged[["date", "price", "pe", "ps"]].reset_index(drop=True)

    @staticmethod
    def _percentile_rank(series: pd.Series, value: float) -> float:
        """Fraction of historical observations strictly below `value` (0-100)."""
        if series.empty or math.isnan(value):
            return np.nan
        return float((series < value).mean() * 100.0)

    def detect_valuation_anomaly(self, ts: pd.DataFrame) -> Dict[str, Any]:
        """
        Fit an Isolation Forest on the joint (P/E, P/S) history and judge whether the
        *latest* observation is a statistical outlier.

        Critical nuance: Isolation Forest flags outliers without telling you which
        DIRECTION they sit in. An anomaly could be unusually expensive OR unusually
        cheap. We therefore also compute the current percentile rank of P/E and P/S
        within the stock's own history and only interpret a *low-percentile* anomaly
        as genuine valuation "headroom".
        """
        result: Dict[str, Any] = {"available": False}
        # Need a reasonable sample for the forest to mean anything.
        if ts is None or len(ts) < 60:
            result["reason"] = ("Insufficient reconstructed valuation history "
                                "(need >= 60 daily observations).")
            return result

        X = ts[["pe", "ps"]].to_numpy()

        iso = IsolationForest(
            n_estimators=self.iso_n_estimators,
            contamination=self.iso_contamination,
            random_state=self.iso_random_state,
        )
        # labels: -1 == anomaly, +1 == inlier ; scores: higher == more "normal"
        labels = iso.fit_predict(X)
        scores = iso.decision_function(X)

        current = ts.iloc[-1]
        current_pe = float(current["pe"])
        current_ps = float(current["ps"])
        is_anomaly = labels[-1] == -1

        pe_pctile = self._percentile_rank(ts["pe"], current_pe)
        ps_pctile = self._percentile_rank(ts["ps"], current_ps)
        mean_pctile = np.nanmean([pe_pctile, ps_pctile])

        # Directional interpretation.
        if is_anomaly and mean_pctile <= 25:
            interpretation = ("Current valuation is a statistical OUTLIER on the CHEAP "
                              "side of its own history -> meaningful headroom signal.")
        elif is_anomaly and mean_pctile >= 75:
            interpretation = ("Current valuation is a statistical OUTLIER on the "
                              "EXPENSIVE side -> stretched, limited headroom.")
        elif is_anomaly:
            interpretation = ("Current valuation is a statistical outlier, but not "
                              "clearly cheap or expensive vs history.")
        else:
            interpretation = ("Current valuation sits within the stock's normal "
                              "historical range (not an outlier).")

        result.update({
            "available": True,
            "observations": int(len(ts)),
            "history_start": ts["date"].iloc[0].date().isoformat(),
            "history_end": ts["date"].iloc[-1].date().isoformat(),
            "current_pe": current_pe,
            "current_ps": current_ps,
            "pe_percentile": pe_pctile,
            "ps_percentile": ps_pctile,
            "mean_percentile": float(mean_pctile),
            "is_current_anomaly": bool(is_anomaly),
            "current_anomaly_score": float(scores[-1]),
            "min_anomaly_score": float(scores.min()),
            "interpretation": interpretation,
        })
        return result

    # --------------------------------------------------------------------------------
    #  COMPOSITE HEADROOM SCORE
    # --------------------------------------------------------------------------------
    def _compute_headroom_score(self, ev: StockEvaluation) -> None:
        """
        Blend the traditional and statistical signals into one 0-100 headroom score.
        Each sub-score is itself 0-100; missing components are dropped and the weights
        renormalized so a stock isn't penalized for a metric we simply couldn't build.
        """
        sub: Dict[str, float] = {}

        # Graham: upside to the Graham Number.
        if ev.price and ev.price > 0 and not math.isnan(ev.graham_number):
            sub["graham"] = smooth_score(ev.graham_number / ev.price - 1.0)

        # DCF: upside to intrinsic value.
        if ev.price and ev.price > 0 and not math.isnan(ev.dcf_value_per_share):
            sub["dcf"] = smooth_score(ev.dcf_value_per_share / ev.price - 1.0)

        # FCF yield: 0% -> 0, ~8% -> ~80, >=10% -> 100 (linear, clipped).
        if not math.isnan(ev.fcf_yield):
            sub["fcf_yield"] = float(np.clip(ev.fcf_yield * 1000.0, 0.0, 100.0))

        # Valuation percentile: cheaper-than-history -> higher headroom.
        ad = ev.anomaly_detail
        if ad.get("available") and not math.isnan(ad.get("mean_percentile", np.nan)):
            sub["valuation_pctile"] = float(np.clip(100.0 - ad["mean_percentile"],
                                                    0.0, 100.0))

        if not sub:
            ev.headroom_score = np.nan
            ev.score_breakdown = {}
            return

        weights = {k: self.score_weights[k] for k in sub}
        total_w = sum(weights.values())
        ev.headroom_score = sum(sub[k] * weights[k] for k in sub) / total_w
        ev.score_breakdown = sub

    # --------------------------------------------------------------------------------
    #  PUBLIC: evaluate one stock end-to-end
    # --------------------------------------------------------------------------------
    def evaluate_stock(self, ticker: str) -> StockEvaluation:
        ticker = ticker.upper().strip()
        ev = StockEvaluation(ticker=ticker)

        overview = self.client.get_overview(ticker)
        if not overview or overview.get("Symbol") is None:
            ev.notes.append("OVERVIEW returned no data; ticker may be unsupported.")
            return ev

        income = self.client.get_income_statement(ticker)
        balance = self.client.get_balance_sheet(ticker)
        cashflow = self.client.get_cash_flow(ticker)
        price_series = self.client.get_time_series_daily(ticker)

        # --- current price (last close) ---
        ts_key = next((k for k in price_series if "Time Series" in k), None)
        if ts_key:
            latest_day = sorted(price_series[ts_key].keys())[-1]
            ev.price = safe_float(price_series[ts_key][latest_day]["4. close"])

        ev.market_cap = safe_float(overview.get("MarketCapitalization"))

        # --- traditional value metrics ---
        ev.eps = safe_float(overview.get("EPS"))
        ev.book_value_per_share = safe_float(overview.get("BookValue"))
        ev.graham_number = self.graham_number(ev.eps, ev.book_value_per_share)
        ev.peg_ratio = safe_float(overview.get("PEGRatio"))  # AV-provided forward PEG

        latest_cf = self._latest_report(cashflow.get("annualReports", []))
        fcf = self.free_cash_flow(latest_cf)
        if not math.isnan(fcf) and ev.market_cap and ev.market_cap > 0:
            ev.fcf_yield = fcf / ev.market_cap     # FCF Yield = FCF / Market Cap

        latest_bs = self._latest_report(balance.get("annualReports", []))
        total_debt = self._total_debt(latest_bs)
        equity = safe_float(latest_bs.get("totalShareholderEquity"))
        if not math.isnan(total_debt) and not math.isnan(equity) and equity > 0:
            ev.debt_to_equity = total_debt / equity

        # --- DCF baseline ---
        ev.dcf_detail = self.discounted_cash_flow(overview, latest_bs, cashflow)
        ev.dcf_value_per_share = ev.dcf_detail.get("value_per_share", np.nan)

        # --- statistical valuation anomaly (Isolation Forest) ---
        ts = self._build_valuation_timeseries(ticker, income, overview, price_series)
        ev.anomaly_detail = self.detect_valuation_anomaly(ts)
        if not ev.anomaly_detail.get("available"):
            ev.notes.append(ev.anomaly_detail.get("reason", "Anomaly model unavailable."))

        # --- composite headroom score ---
        self._compute_headroom_score(ev)
        return ev

    # ================================================================================
    #  MODULE 3:  DEEP VALUE ML SCREENER  (K-Means noise filtration)
    # ================================================================================
    #
    #  The screener assumes the input universe is *already* a basket of cheap-looking
    #  candidates (e.g. pre-filtered on low P/E or P/B). Cheapness alone catches value
    #  TRAPS: structurally weak firms that are cheap for a reason. So the four features
    #  here measure financial SOUNDNESS, and K-Means separates the healthy subset (true
    #  deep value) from the unhealthy noise (traps). All four are oriented "higher =
    #  better", which lets us rank clusters by the height of their centroid.
    #
    #     Current Ratio    : short-term liquidity / solvency cushion
    #     ROIC             : capital efficiency (NOPAT / Invested Capital)
    #     FCF growth (YoY) : is the cash engine improving?
    #     Operating Margin : core profitability of the business
    # --------------------------------------------------------------------------------
    def _tax_rate(self, income_report: dict) -> float:
        """Effective tax rate, clamped to [0, 0.5]; defaults to 21% statutory."""
        pretax = safe_float(income_report.get("incomeBeforeTax"))
        tax = safe_float(income_report.get("incomeTaxExpense"))
        if not math.isnan(pretax) and pretax > 0 and not math.isnan(tax):
            return float(np.clip(tax / pretax, 0.0, 0.5))
        return 0.21

    def extract_features(self, ticker: str) -> Dict[str, Any]:
        """Build the 4-feature fundamental quality vector for one ticker."""
        ticker = ticker.upper().strip()
        feats: Dict[str, Any] = {"ticker": ticker}

        overview = self.client.get_overview(ticker)
        income = self.client.get_income_statement(ticker)
        balance = self.client.get_balance_sheet(ticker)
        cashflow = self.client.get_cash_flow(ticker)

        latest_inc = self._latest_report(income.get("annualReports", []))
        # Most recent quarter for liquidity (more current than annual).
        latest_bs = self._latest_report(balance.get("quarterlyReports", [])) or \
            self._latest_report(balance.get("annualReports", []))

        # --- Current Ratio ---
        cur_assets = safe_float(latest_bs.get("totalCurrentAssets"))
        cur_liab = safe_float(latest_bs.get("totalCurrentLiabilities"))
        feats["current_ratio"] = (cur_assets / cur_liab
                                  if cur_liab and cur_liab > 0 else np.nan)

        # --- ROIC = NOPAT / Invested Capital ---
        ebit = safe_float(latest_inc.get("operatingIncome"))      # EBIT proxy
        tax_rate = self._tax_rate(latest_inc)
        nopat = ebit * (1.0 - tax_rate) if not math.isnan(ebit) else np.nan
        ann_bs = self._latest_report(balance.get("annualReports", []))
        equity = safe_float(ann_bs.get("totalShareholderEquity"))
        debt = self._total_debt(ann_bs)
        cash = safe_float(ann_bs.get("cashAndShortTermInvestments"))
        if math.isnan(cash):
            cash = safe_float(ann_bs.get("cashAndCashEquivalentsAtCarryingValue"))
        invested_capital = np.nansum([equity, debt]) - (0.0 if math.isnan(cash) else cash)
        feats["roic"] = (nopat / invested_capital
                         if (not math.isnan(nopat) and invested_capital > 0) else np.nan)

        # --- FCF growth (latest annual YoY) ---
        cf_reports = cashflow.get("annualReports", [])
        if len(cf_reports) >= 2:
            fcf_new = self.free_cash_flow(cf_reports[0])
            fcf_old = self.free_cash_flow(cf_reports[1])
            if not math.isnan(fcf_new) and not math.isnan(fcf_old) and fcf_old != 0:
                feats["fcf_growth"] = (fcf_new - fcf_old) / abs(fcf_old)
            else:
                feats["fcf_growth"] = np.nan
        else:
            feats["fcf_growth"] = np.nan

        # --- Operating Margin (prefer AV TTM, else compute from latest annual) ---
        op_margin = safe_float(overview.get("OperatingMarginTTM"))
        if math.isnan(op_margin):
            rev = safe_float(latest_inc.get("totalRevenue"))
            op_inc = safe_float(latest_inc.get("operatingIncome"))
            op_margin = op_inc / rev if (rev and rev > 0 and not math.isnan(op_inc)) else np.nan
        feats["operating_margin"] = op_margin

        return feats

    def screen_universe(self, tickers: List[str],
                        n_clusters: Optional[int] = None) -> Dict[str, Any]:
        """
        Run the K-Means deep-value screen across a basket of tickers.

        Steps:
            1. Build the 4-feature matrix (rows with any missing feature are dropped).
            2. StandardScaler -> zero-mean/unit-variance (K-Means is distance-based and
               will otherwise be dominated by whichever feature has the largest scale).
            3. Pick k by best silhouette score over a small range (or use the supplied
               n_clusters).
            4. Fit K-Means; score each cluster by the mean of its standardized centroid
               coordinates (all features are "higher = better", so the tallest centroid
               is the highest-quality / true deep-value cluster).
            5. Return the members of that winning cluster as the names that passed.
        """
        # ---- 1. feature matrix ----
        rows = []
        for t in tickers:
            try:
                rows.append(self.extract_features(t))
            except RuntimeError as exc:
                print(f"  ! skipping {t}: {exc}")
        feature_cols = ["current_ratio", "roic", "fcf_growth", "operating_margin"]
        df = pd.DataFrame(rows)
        if df.empty:
            return {"error": "No feature data could be retrieved for any ticker."}

        complete = df.dropna(subset=feature_cols).reset_index(drop=True)
        dropped = sorted(set(df["ticker"]) - set(complete["ticker"]))
        if len(complete) < 3:
            return {
                "error": "Need at least 3 tickers with complete fundamentals to cluster.",
                "usable": complete["ticker"].tolist(),
                "dropped_incomplete": dropped,
            }

        # ---- 2. normalize ----
        X = complete[feature_cols].to_numpy()
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)

        # ---- 3. choose k ----
        n = len(complete)
        if n_clusters is None:
            best_k, best_sil = 2, -1.0
            # silhouette needs 2 <= k <= n-1
            for k in range(2, min(7, n)):
                km = KMeans(n_clusters=k, n_init=10, random_state=42)
                lbl = km.fit_predict(Xs)
                if len(set(lbl)) < 2:
                    continue
                sil = silhouette_score(Xs, lbl)
                if sil > best_sil:
                    best_k, best_sil = k, sil
            n_clusters = best_k
            chosen_silhouette = best_sil
        else:
            chosen_silhouette = np.nan

        # ---- 4. fit final model ----
        km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
        complete["cluster"] = km.fit_predict(Xs)

        # Quality score per cluster = mean of standardized centroid coordinates.
        # (Equal weighting; every feature is oriented so that higher == better.)
        centroid_quality = km.cluster_centers_.mean(axis=1)
        best_cluster = int(np.argmax(centroid_quality))
        worst_cluster = int(np.argmin(centroid_quality))

        # ---- 5. cluster profiles in raw (interpretable) units ----
        profiles = []
        for c in range(n_clusters):
            members = complete[complete["cluster"] == c]
            profiles.append({
                "cluster": c,
                "size": int(len(members)),
                "quality_score": float(centroid_quality[c]),
                "tickers": members["ticker"].tolist(),
                "mean_current_ratio": float(members["current_ratio"].mean()),
                "mean_roic": float(members["roic"].mean()),
                "mean_fcf_growth": float(members["fcf_growth"].mean()),
                "mean_operating_margin": float(members["operating_margin"].mean()),
                "is_deep_value": c == best_cluster,
                "is_value_trap": c == worst_cluster,
            })
        profiles.sort(key=lambda p: p["quality_score"], reverse=True)

        passed = complete[complete["cluster"] == best_cluster]["ticker"].tolist()

        return {
            "n_clusters": n_clusters,
            "silhouette": chosen_silhouette,
            "best_cluster": best_cluster,
            "worst_cluster": worst_cluster,
            "passed_tickers": passed,
            "profiles": profiles,
            "feature_table": complete[["ticker"] + feature_cols + ["cluster"]],
            "dropped_incomplete": dropped,
        }

    # ================================================================================
    #  MODULE 4:  TERMINAL DASHBOARDS
    # ================================================================================
    @staticmethod
    def _rule(char: str = "=", width: int = 78) -> str:
        return char * width

    def print_stock_dashboard(self, ev: StockEvaluation) -> None:
        print("\n" + self._rule("="))
        print(f"  HEADROOM & POTENTIAL DASHBOARD  ::  {ev.ticker}")
        print(self._rule("="))

        if ev.notes:
            for note in ev.notes:
                print(f"  note: {note}")

        # --- snapshot ---
        print(f"\n  Last close ............ {fmt_money(ev.price)}")
        print(f"  Market cap ............ {fmt_money(ev.market_cap)}")

        # --- composite score ---
        score = ev.headroom_score
        band = ("N/A" if math.isnan(score) else
                "HIGH headroom" if score >= 65 else
                "MODERATE headroom" if score >= 45 else
                "LOW headroom")
        print(f"\n  >>> HEADROOM SCORE ....  {fmt_ratio(score, 1):>6} / 100   [{band}]")
        if ev.score_breakdown:
            parts = "   ".join(f"{k}={fmt_ratio(v, 0)}"
                               for k, v in ev.score_breakdown.items())
            print(f"      components:  {parts}")

        # --- traditional metrics ---
        print("\n  " + self._rule("-", 60))
        print("  TRADITIONAL VALUE METRICS")
        print("  " + self._rule("-", 60))
        gn, px = ev.graham_number, ev.price
        gap = (f"  ({fmt_pct(gn / px - 1)} vs price)"
               if (not math.isnan(gn) and px and px > 0) else "")
        print(f"    Graham Number ......... {fmt_money(gn)}{gap}")
        print(f"    PEG ratio ............. {fmt_ratio(ev.peg_ratio)}")
        print(f"    FCF yield ............. {fmt_pct(ev.fcf_yield)}")
        print(f"    Debt / Equity ......... {fmt_ratio(ev.debt_to_equity)}")

        # --- DCF ---
        dcf = ev.dcf_detail
        print("\n  " + self._rule("-", 60))
        print("  DISCOUNTED CASH FLOW (baseline)")
        print("  " + self._rule("-", 60))
        if math.isnan(ev.dcf_value_per_share):
            print(f"    DCF value ............. N/A "
                  f"({dcf.get('reason', 'insufficient data')})")
        else:
            up = (ev.dcf_value_per_share / ev.price - 1.0
                  if ev.price and ev.price > 0 else np.nan)
            print(f"    Intrinsic value/share . {fmt_money(ev.dcf_value_per_share)}  "
                  f"(implied {fmt_pct(up)} vs price)")
            print(f"      discount rate ....... {fmt_pct(dcf['discount_rate'])}   "
                  f"stage-1 growth: {fmt_pct(dcf['stage1_growth'])}   "
                  f"terminal: {fmt_pct(dcf['terminal_growth'])}")
            print(f"      enterprise value .... {fmt_money(dcf['enterprise_value'])}   "
                  f"net debt: {fmt_money(dcf['net_debt'])}")

        # --- statistical anomaly ---
        ad = ev.anomaly_detail
        print("\n  " + self._rule("-", 60))
        print("  STATISTICAL VALUATION ANOMALY  (Isolation Forest on P/E & P/S)")
        print("  " + self._rule("-", 60))
        if not ad.get("available"):
            print(f"    Unavailable: {ad.get('reason', 'n/a')}")
        else:
            flag = "YES (outlier)" if ad["is_current_anomaly"] else "no (in-range)"
            print(f"    History window ........ {ad['history_start']} -> "
                  f"{ad['history_end']}  ({ad['observations']} obs)")
            print(f"    Current P/E ........... {fmt_ratio(ad['current_pe'])}  "
                  f"(pctile {fmt_ratio(ad['pe_percentile'], 0)})")
            print(f"    Current P/S ........... {fmt_ratio(ad['current_ps'])}  "
                  f"(pctile {fmt_ratio(ad['ps_percentile'], 0)})")
            print(f"    Current is anomaly? ... {flag}")
            print(f"    Read: {ad['interpretation']}")

        print("\n" + self._rule("="))

    def print_screener_dashboard(self, result: Dict[str, Any]) -> None:
        print("\n" + self._rule("="))
        print("  DEEP VALUE ML SCREENER  ::  K-Means noise filtration")
        print(self._rule("="))

        if "error" in result:
            print(f"  ERROR: {result['error']}")
            if result.get("usable"):
                print(f"  usable tickers: {', '.join(result['usable'])}")
            if result.get("dropped_incomplete"):
                print(f"  dropped (incomplete): {', '.join(result['dropped_incomplete'])}")
            print(self._rule("="))
            return

        sil = result["silhouette"]
        print(f"\n  Clusters (k) .......... {result['n_clusters']}"
              + (f"   (chosen via silhouette = {fmt_ratio(sil)})"
                 if not math.isnan(sil) else "   (k supplied)"))
        if result["dropped_incomplete"]:
            print(f"  Dropped (incomplete) .. {', '.join(result['dropped_incomplete'])}")

        # --- cluster comparison table ---
        print("\n  Cluster comparison (mean raw features, ranked by quality):")
        print("  " + self._rule("-", 74))
        print(f"    {'Clu':<4}{'n':<4}{'Quality':<9}{'CurRatio':<10}"
              f"{'ROIC':<9}{'FCFgr':<9}{'OpMargin':<10}{'Label'}")
        print("  " + self._rule("-", 74))
        for p in result["profiles"]:
            label = ("DEEP VALUE *" if p["is_deep_value"]
                     else "value trap" if p["is_value_trap"] else "")
            print(f"    {p['cluster']:<4}{p['size']:<4}"
                  f"{fmt_ratio(p['quality_score']):<9}"
                  f"{fmt_ratio(p['mean_current_ratio']):<10}"
                  f"{fmt_pct(p['mean_roic'], 0):<9}"
                  f"{fmt_pct(p['mean_fcf_growth'], 0):<9}"
                  f"{fmt_pct(p['mean_operating_margin'], 0):<10}{label}")

        # --- the winners ---
        print("\n  " + self._rule("-", 74))
        print(f"  >>> OPTIMAL DEEP-VALUE CLUSTER: #{result['best_cluster']}  "
              f"(structurally sound, undervalued)")
        print("  " + self._rule("-", 74))
        passed = result["passed_tickers"]
        if passed:
            for t in passed:
                print(f"      [PASS]  {t}")
        else:
            print("      (no tickers in the winning cluster)")

        print("\n" + self._rule("="))


# ====================================================================================
#  DEMO / ENTRY POINT
# ====================================================================================
def _build_arg_parser() -> "argparse.ArgumentParser":
    import argparse
    p = argparse.ArgumentParser(
        prog="deep_research_tool",
        description="Deep Research & Deep Value screening tool "
                    "(Alpha Vantage REST API + scikit-learn).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("-t", "--ticker", default="AAPL",
                   help="Ticker for the single-stock headroom evaluation "
                        "(use 'none' to skip).")
    p.add_argument("-s", "--screen",
                   default="F,T,INTC,PFE,KHC,VZ,BAC,C",
                   help="Comma-separated tickers for the deep-value screener "
                        "(use 'none' to skip). NOTE: ~4 API calls per ticker.")
    p.add_argument("--clusters", type=int, default=None,
                   help="Force a fixed K for K-Means (default: auto via silhouette).")
    p.add_argument("--rate-limit", type=float, default=15.0,
                   help="Seconds between API calls. Lower this on a premium key.")
    p.add_argument("--no-cache", action="store_true",
                   help="Disable the on-disk response cache (av_cache/).")
    return p


def main() -> None:
    args = _build_arg_parser().parse_args()

    # The key is read from the environment (populated from .env by load_dotenv above,
    # or exported directly in the shell / set as a CI secret). It is never hardcoded.
    api_key = os.environ.get("ALPHAVANTAGE_API_KEY")
    if not api_key:
        print("ERROR: ALPHAVANTAGE_API_KEY is not set.\n"
              "  Local : copy .env.example to .env and paste your key, or\n"
              "  Shell : export ALPHAVANTAGE_API_KEY=\"your_key\"\n"
              "  Free key: https://www.alphavantage.co/support/#api-key")
        raise SystemExit(1)

    tool = DeepResearchTool(
        api_key,
        rate_limit_pause=args.rate_limit,
        cache_dir=None if args.no_cache else "av_cache",
        verbose=True,
    )

    # ------------------------------------------------------------------ Module 2
    if args.ticker and args.ticker.lower() != "none":
        print(f"\nEvaluating single-stock headroom for {args.ticker.upper()} ...")
        evaluation = tool.evaluate_stock(args.ticker)
        tool.print_stock_dashboard(evaluation)

    # ------------------------------------------------------------------ Module 3
    # The basket is assumed to be pre-filtered for cheapness; the screener separates
    # the structurally sound names from the value traps.
    if args.screen and args.screen.lower() != "none":
        universe = [t.strip().upper() for t in args.screen.split(",") if t.strip()]
        print(f"\nScreening universe of {len(universe)} tickers ...")
        screen = tool.screen_universe(universe, n_clusters=args.clusters)
        tool.print_screener_dashboard(screen)


if __name__ == "__main__":
    main()
