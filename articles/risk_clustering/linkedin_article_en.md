# When markets get turbulent, what changes for equities and gold?

Seville, 8 December 2026. It’s the Immaculate Conception public holiday.[1] At noon, Seville Airport reported 15 °C.[2] In this notebook I wanted to see whether a model could separate calm from turbulent markets without being told when crises happened, then use that split to see what long-run averages leave out.

That matters when comparing assets. A single volatility estimate can hide how much risk rises during stress. A single return estimate can hide something just as useful: the asset that earns more in turbulent stretches may not be the one that offers the better return for the risk taken.

## I grouped dates by volatility, not by returns

I started with 32 Yahoo Finance price series covering equity indices, large-cap stocks and commodity futures. After screening for missing data, I kept 26 instruments and aligned them on a common observation calendar. For each instrument, I calculated log returns and measured volatility over a trailing window of 30 returns, including the latest one. After standardising each volatility series, I had **6,158 dates from October 2000 to 2 December 2026**. One cost of using a common calendar: the negative WTI futures price in April 2020 made two log returns undefined, so both dates dropped out of the entire panel.

I fitted a Gaussian mixture model to those 26 volatility measures. It assigns probabilities to each state, and I classified each date using its most probable state. Each component can describe its own pattern of co-movement across volatility measures. That lets the model distinguish dates with similar average volatility but different patterns across instruments. I used K-means as a simpler benchmark on the same data.

## Why I chose two regimes when some metrics preferred six

I tested two to six components. The silhouette score measures how close observations are to their own cluster compared with the nearest alternative. It was highest at two components for the mixture (0.403) and for K-means (0.566). AIC and BIC, which balance likelihood fit against model complexity, both favoured six within the tested range.

[Insert Chart 1: Regime-count diagnostics (`fig_model_selection`) — silhouette, AIC/BIC and K-means inertia for two to six components.]

I kept two states because I wanted distinguishable groups I could interpret. The model with six components fit the distribution better even after the information criteria penalised it for complexity. Two was the better choice for this particular question, not evidence that financial markets have exactly two states. A silhouette of 0.403 also leaves room for overlap.

## The return gap was more revealing than the volatility gap

The lower-volatility state accounted for 80.42% of observations and the higher-volatility state for 19.58%. In the higher-volatility state, annualised volatility of the cross-asset return proxy rose from about **13% to 30%**. Its annualised conditional return moved from about **+14% to −9%**, and its Sharpe ratio fell from 0.76 to −0.31. Sharpe measures excess return per unit of volatility; I used a fixed 4% annual risk-free rate. The proxy is an average of the 26 instruments’ log returns, not the return of a tradable portfolio. The annualised figures describe returns on dates in each state, even when those dates came from separate episodes.

Higher risk is partly what I asked a volatility model to find. The difference in returns is more informative: the model saw volatility estimates, not return direction. Looking back, the nine high-volatility episodes overlapped with periods of stress such as the dot-com bust, the global financial crisis, COVID-19 and the 2025 US tariff shock.

[Insert Chart 2: Prices and volatility by regime (`fig_timeline`) — normalised prices above, average individual rolling volatility below, with high-volatility episodes shaded red.]

The event names were added after fitting. The timeline also shows volatility spikes in 2022 that stayed in the lower-volatility state. The model uses the pattern across instruments rather than a threshold on the average line. The overlap with familiar crises makes the labels easier to interpret; it doesn’t tell me how early the model could have identified them.

## In turbulent markets, Apple led on return and gold led on Sharpe

Across the five instruments I examined in detail, all four equity series (Apple, ExxonMobil, the FTSE 100 and the S&P 500) had lower annualised returns and Sharpe ratios in the high-volatility state. Gold futures were the exception: their conditional annualised return rose from 10.55% to 14.27%, and their Sharpe ratio went from 0.441 to 0.517, even as their volatility increased.

[Insert Chart 3: Cross-asset performance across market regimes (`fig_asset_regime_comparison`) — connected dots compare annualised return, volatility and Sharpe for each instrument.]

Apple still had the highest annualised return in the turbulent state, at 16.27%, compared with gold futures’ 14.27%. But Apple’s annualised volatility was 58.77%, against 23.51% for gold futures. Gold had the higher Sharpe ratio and the lowest volatility of the five instruments in that state. That makes it the more defensive of the two in this sample. To call gold a safe haven, I’d need to test how it moved when equities fell sharply, using returns that reflect an investable futures position.

## What I’d test before using this live

Two consecutive volatility windows share 29 of their 30 returns. That overlap can make the labels persist even though the mixture doesn’t model transitions between states. The full-sample fit also means I can’t tell how the same approach would have classified a date using only information available at the time. I’d start by refitting on expanding windows and measuring what happens **after** each classification on dates held out of the fit.

For now, the two-state model is useful for asking which historical risk and return figures change when markets get turbulent. It hasn’t shown that those changes can be forecast or traded.

*Analysis: David Perez, “Market Regime Identification and Cross-Asset Performance”, Jupyter notebook. Figures are from the saved run.*

## Sources

[1] [BOE: Spain’s 2026 public holiday calendar](https://boe.es/diario_boe/txt.php?id=BOE-A-2025-21667)

[2] [Seville Airport: noon METAR, 8 December 2026 (Iowa Environmental Mesonet)](https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=LEZL&data=metar&year1=2026&month1=12&day1=8&year2=2026&month2=12&day2=9&tz=Etc%2FUTC&format=onlycomma&latlon=no&elev=no&missing=empty&trace=empty&direct=no&report_type=3)

## Discussion

**What out-of-sample test would convince you that these regime labels add information beyond a simple trailing-volatility threshold?**
