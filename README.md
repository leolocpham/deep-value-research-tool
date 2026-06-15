# Deep Value Research Tool

A quantitative research tool built on the [Alpha Vantage](https://www.alphavantage.co/)
REST API and [scikit-learn](https://scikit-learn.org/). It combines traditional value
investing math with statistical / ML models to (a) score a single stock's valuation
**headroom** and (b) screen a basket of equities for **deep value**, filtering out
"value traps."

> **Not investment advice.** Every figure here rests on assumptions you control
> (discount rate, growth fade, anomaly contamination, number of clusters). Treat the
> output as a research starting point and tune it to your own thesis.

---

## 🔐 API key handling (read this first)

Your Alpha Vantage key is loaded from a **git-ignored `.env` file** — it is never
hardcoded into the source and never committed.

```bash
cp .env.example .env      # then paste your key into .env
```

`.env` is listed in `.gitignore`. Before your first commit, confirm it will not be
pushed:

```bash
git status                # .env must NOT appear in the list
```

If you ever paste a key somewhere public or commit one by accident, treat it as
compromised and request a fresh (free) one from Alpha Vantage.

---

## Features

### Module 1 — Single Stock "Headroom" Evaluator
Traditional value metrics plus a statistical anomaly model:

| Metric | Formula / Source |
| --- | --- |
| **Graham Number** | `√(22.5 × EPS × BookValuePerShare)` |
| **PEG ratio** | Alpha Vantage `OVERVIEW` |
| **FCF Yield** | `(Operating CF − CapEx) / Market Cap` |
| **Debt / Equity** | `Total Debt / Total Shareholder Equity` |
| **DCF baseline** | 2-stage FCF model, CAPM discount rate, EV → equity via net debt |
| **Valuation anomaly** | **Isolation Forest** on reconstructed TTM P/E & P/S history |

The Isolation Forest only flags *outliers*, not direction — so it is paired with the
current valuation's **historical percentile rank**, and only a *low-percentile* outlier
is read as genuine headroom. All signals roll up into a single 0–100 **Headroom Score**.

### Module 2 — Deep Value ML Screener
**K-Means** clustering on four soundness features — Current Ratio, ROIC, FCF growth,
Operating Margin — applied to a basket assumed pre-filtered for cheapness. Features are
standardized, `k` is chosen by silhouette score, and the cluster with the strongest
centroid is flagged as the **deep-value** group; the weakest is the **value-trap** group.

---

## Setup

```bash
git clone https://github.com/<your-username>/deep-value-research-tool.git
cd deep-value-research-tool

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env             # paste your Alpha Vantage key into .env
```

## Usage

```bash
# Defaults: evaluate AAPL, then screen a sample basket
python deep_research_tool.py

# Evaluate a specific ticker only
python deep_research_tool.py --ticker MSFT --screen none

# Run the deep-value screener on your own basket
python deep_research_tool.py --ticker none --screen "F,T,INTC,PFE,KHC,VZ"

# On a premium key, drop the delay between calls
python deep_research_tool.py --rate-limit 1.0
```

| Flag | Description |
| --- | --- |
| `-t`, `--ticker` | Ticker for the headroom evaluation (`none` to skip) |
| `-s`, `--screen` | Comma-separated tickers for the screener (`none` to skip) |
| `--clusters` | Force a fixed K for K-Means (default: auto via silhouette) |
| `--rate-limit` | Seconds between API calls (lower on a premium key) |
| `--no-cache` | Disable the on-disk response cache |

### ⏱️ Rate limits
Alpha Vantage's **free tier is small** (a handful of calls per minute and a limited
daily cap). The screener uses **~4 calls per ticker**, so an 8-name basket is ~32 calls.
Responses are cached to `av_cache/` (git-ignored) so re-runs don't re-spend your quota.

---

## Project structure

```
deep-value-research-tool/
├── deep_research_tool.py     # the tool (DeepResearchTool + AlphaVantageClient)
├── requirements.txt
├── .env.example              # template (safe to commit)
├── .env                      # your key (git-ignored, never committed)
├── .gitignore
├── LICENSE
├── README.md
└── .github/workflows/ci.yml  # syntax check across Python versions
```

## Known limitations
- Historical P/E and P/S are **reconstructed** by aligning daily prices with TTM
  fundamentals. Only the *current* share count is available on the free tier, so older
  ratios carry a small bias (fine for relative outlier detection).
- `TIME_SERIES_DAILY` returns **unadjusted** close prices; the adjusted series is premium.
- Field names in Alpha Vantage occasionally change; if a metric returns `N/A`, verify the
  raw JSON field names against the current API docs.

## License
MIT — see [LICENSE](LICENSE).
