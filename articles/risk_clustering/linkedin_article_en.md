

# Identifying Financial Market Regimes Through Volatility

## An empirical analysis using Gaussian mixture models

Seville, 8 December 2026. It’s the Immaculate Conception public holiday, and Seville Airport reported 15 °C at noon. 

Financial markets do not behave uniformly over time. Extended periods of relative stability alternate with episodes of uncertainty, financial distress and substantial price fluctuations. Yet many conventional approaches to financial analysis rely on historical averages, implicitly treating observations generated under very different market conditions as comparable.

This raises a fundamental question: **can financial markets be better understood as a collection of distinct statistical regimes rather than a single, homogeneous process?**

Volatility provides a natural starting point. Beyond measuring the magnitude of price fluctuations, volatility reflects changes in market uncertainty and risk. It also exhibits persistence: periods of elevated volatility tend to be followed by further turbulent observations, while relatively stable conditions can persist for extended periods.

However, market turbulence is not necessarily an isolated phenomenon. Changes in volatility can occur simultaneously across geographical markets, sectors and asset classes, and their joint behaviour may contain information that individual volatility measures overlook.

This motivated me to investigate whether the collective volatility behaviour of financial instruments could reveal meaningful market regimes without explicitly defining crisis periods, imposing arbitrary volatility thresholds or using historical event labels during estimation.

The analysis addresses three questions:

1. Can an unsupervised learning model identify statistically distinguishable market volatility regimes?
2. Do the inferred regimes exhibit meaningful differences in financial risk, returns and historical behaviour?
3. How does the performance of individual financial instruments change across these market conditions?

The objective is not to predict the next financial crisis, but to develop a framework for understanding how financial markets behave under different conditions.

## Identifying market regimes through volatility

I started with 32 Yahoo Finance price series covering international equity indices, large-cap stocks and commodity futures. After screening for missing data and aligning the retained instruments on a common observation calendar, the final universe consisted of 26 financial series.

For each instrument, I calculated logarithmic returns and estimated volatility using a trailing window of 30 observations. After feature construction and standardisation, the modelling dataset contained **6,158 observations between October 2000 and December 2026**, each represented by 26 volatility measures.

I fitted a Gaussian mixture model (GMM) to this multivariate feature space.

Unlike approaches based on a single volatility indicator, the GMM can identify differences in both the magnitude and the joint structure of volatility across financial instruments. Two periods with similar average market volatility may nevertheless exhibit substantially different patterns of risk across markets.

The model estimates the probability of each observation belonging to each statistical component. Each date is subsequently assigned to its most probable regime.

I also introduced K-means as a simpler, distance-based benchmark to evaluate whether the underlying clustering structure was supported by a different modelling approach.

Importantly, asset return direction and historical crisis dates were not used as direct clustering features.

## How many market regimes should we distinguish?

I evaluated specifications containing between two and six components, considering statistical fit, cluster separation, model complexity and temporal continuity.

The results revealed an interesting methodological trade-off.

The silhouette score, which measures cluster cohesion and separation, reached its maximum at two components for both the Gaussian mixture model (0.403) and K-means (0.566).

However, the Akaike and Bayesian information criteria favoured six components within the tested range.

*[Insert Figure 1 — Regime-count diagnostics: silhouette scores, information criteria and K-means inertia.]*

A more complex model can provide a better statistical representation of the underlying probability distribution without necessarily producing clearly distinguishable or economically interpretable states.

I selected two components because my objective was to identify a parsimonious representation of broad market conditions, rather than capture every possible source of heterogeneity in the volatility distribution.

This does not imply that financial markets have exactly two regimes. Instead, it suggests that a two-state representation provides a useful starting point for the research question considered here.

## Do the identified regimes have economic meaning?

Identifying statistically distinguishable clusters is only the first stage of the analysis. The next question is whether those clusters correspond to meaningful differences in financial market behaviour.

In the original unstandardised specification, the low-volatility regime accounted for approximately 80% of observations, while the high-volatility regime represented the remaining 20%.

| Metric | Low-volatility regime | High-volatility regime |
|---|---:|---:|
| Annualised return | 14% | −9% |
| Annualised volatility | 13% | 30% |
| Sharpe ratio | 0.76 | −0.31 |

These results suggest that the higher-volatility state is characterised not only by greater risk but also by weaker conditional returns and risk-adjusted performance.

The difference in volatility is partly expected, since volatility is the variable used to identify the regimes. The deterioration in returns is particularly interesting because return direction was not directly supplied to the clustering model.

*[Insert Figure 2 — Normalised asset prices and market volatility across historical regimes.]*

The historical interpretation of the inferred regimes also reveals periods of elevated volatility associated with familiar episodes of financial stress, including the dot-com crisis, the global financial crisis, the European sovereign debt crisis, COVID-19 and the 2025 US tariff shock.

These historical events were labelled after estimation. The model was not instructed to identify them.

Nevertheless, I interpret this historical correspondence as evidence of economic plausibility rather than independent forecasting validation.

## What changes across financial instruments?

One of the most useful applications of regime identification is the analysis of conditional financial performance.

Traditional long-run performance metrics can conceal substantial differences in how individual instruments behave under changing market conditions. By separating observations into volatility regimes, it becomes possible to investigate which assets exhibit greater sensitivity to financial turbulence and which demonstrate comparatively defensive characteristics.

*[Insert Figure 3 — Cross-asset performance across market regimes.]*

The original unstandardised specification revealed considerable heterogeneity across the five instruments examined in detail.

All four selected equity instruments experienced lower annualised returns and Sharpe ratios during high-volatility conditions. Gold futures, by contrast, exhibited improved conditional returns and risk-adjusted performance.

Apple maintained a comparatively high positive conditional return during turbulent periods, but its volatility increased substantially. Gold futures offered a lower absolute return than Apple in that regime, while achieving a higher Sharpe ratio.

This distinction illustrates why evaluating financial instruments exclusively through their historical returns can produce an incomplete assessment of their performance.

The instrument with the highest return is not necessarily the instrument offering the highest return per unit of risk.

These findings are descriptive. Establishing gold's properties as a hedge or safe haven would require a separate examination of its conditional relationship with equity market losses.


## Final thoughts

The central insight of this analysis is that financial risk and performance should not necessarily be treated as constant characteristics of financial instruments.

They evolve with prevailing market conditions.

Identifying volatility regimes offers a framework for exploring this variation, understanding the joint behaviour of financial markets and investigating how the risk–return characteristics of different instruments change during periods of stability and turbulence.

For now, the model provides a descriptive representation of historical market behaviour. Its predictive value remains an open research question.

---

*Analysis: David Perez, “Market Regime Identification and Cross-Asset Performance”, Jupyter notebook. Figures are from the saved run.
Notebook available at: https://github.com/davidpd7/diario-quant/blob/main/articles/risk_clustering/notebook.ipynb*
