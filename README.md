# Project Bayoneta

Quantitative research on cross-asset markets: regime detection, portfolio
metrics, and reproducible data pipelines. This is the **experiments** repo —
analysis is developed here and published results live in
[`diario-quant`](https://github.com/davidpd7/diario-quant).

## Contents

| Area | Modules | Purpose |
|---|---|---|
| Data ingestion | `src/data/fetcher`, `loader`, `extractor` | Download Yahoo Finance price histories with bounded retries; read/write CSV and Parquet through interchangeable inputs/outputs |
| Data preparation | `src/data/transformer` | Log returns, trailing volatility, and composable per-instrument pipeline steps with contextual error reporting |
| Models | `src/models`, `src/models/cluster` | Shared model-result storage and diagnostics; K-means and Gaussian mixture clustering with silhouette, AIC/BIC and inertia evaluation |
| Metrics | `src/metrics` | Plugin-based portfolio analytics: Sharpe ratio, max drawdown, VaR/CVaR, tail-risk, distribution and benchmark comparisons |
| Reports | `src/reports` | Tabular report interfaces and missing-data summaries |
| Utilities | `src/utils` | Notebook-to-script and notebook-to-JSON converters |

## Published work

- **Risk clustering across markets** — regime detection on 26 equity and
  commodity instruments (2000–2026) via GMM/K-means, and what two volatility
  regimes reveal about returns, Sharpe and gold's behavior in turbulent
  markets:
  `articles/risk_clustering/`

## Getting started

Requires Python >= 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                       # install dependencies (project itself is not packaged: uv package = false)
uv run pytest                 # run the test suite under src/
```

## Project layout

```
src/            # library code: data, models, metrics, reports
articles/       # one folder per published result, with notebook and rendered article
docs/           # documentation
```

## Repo conventions

- `project_bayoneta` is private; only finished, publishable results are
  copied to the public `diario-quant` repo (see the sync script in
  `../sync_bayoneta_to_diario.sh`).
- Config lives in `pyproject.toml`; data files (CSV/Parquet/JSON) are
  git-ignored.