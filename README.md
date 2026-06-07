# VOO Forecasting and Risk Framework

## Project Summary

This project investigates whether it is possible to build a useful forecasting model for VOO, the Vanguard S&P 500 ETF, over a 12- to 24-month horizon.

The original goal was to answer a practical investing question:

> If I invest in VOO now and continue contributing monthly, what is the likely outcome over the next two years, and how much downside risk should I expect?

The project evolved from simple historical analysis into a full research workflow:

1. Build a monthly VOO/SPY modeling dataset.
2. Test simple historical baselines.
3. Add market, macro, volatility, credit, rates, oil, dollar, and breadth features.
4. Train regularized predictive models.
5. Test analog-based forecasting.
6. Add FRED macroeconomic data.
7. Run Monte Carlo simulations for a real contribution plan.
8. Run historical and synthetic stress tests.
9. Convert the findings into investment policy rules.

The final conclusion is intentionally conservative:

> The project is useful as a risk-awareness and investment-discipline framework, but not as a high-confidence short-term return prediction engine.

Complex models did not reliably beat simple historical baselines. This is itself an important result.

---

## Investment Context

The project is centered on this investment plan:

* Initial investment: `$3,500`
* Monthly contribution: `$170`
* Horizon: `24 months`
* Asset: `VOO`, using `SPY` as a longer-history proxy where needed

Because VOO’s own history begins in 2010, SPY was used as the main long-history adjusted-price proxy for S&P 500 total-return behavior.

---

## Data Sources

### Yahoo Finance

Yahoo Finance was used for market data.

### FRED

FRED macro data was later added through `fredapi`.

FRED features were lagged by one month to reduce look-ahead bias.

---

## Feature Engineering

The model dataset was monthly. Features included:

### Momentum and Trend
### Volatility and Risk Sentiment
### Rates and Yield Curve
### Credit and Breadth
### Macro Variables from FRED

---

## Target Variables

The project modeled both return and risk outcomes:

### Return Targets

* 1-month future return
* 3-month future return
* 6-month future return
* 12-month future return
* 24-month future return

### Downside Probability Targets

* Whether 12-month return is negative
* Whether 24-month return is negative
* Whether a -10% drawdown occurs within 12 months
* Whether a -20% drawdown occurs within 12 months
* Whether a -30% drawdown occurs within 24 months

### Drawdown Severity Targets

* Maximum drawdown over the next 12 months
* Maximum drawdown over the next 24 months

---

## Methodology

### 1. Historical Baselines

The first benchmark was intentionally simple:

* Historical average 12-month return
* Historical average 24-month return
* Historical probability of negative returns
* Historical probability of drawdowns

This baseline became the benchmark that all models needed to beat.

### 2. Regularized ML Models

The project tested:

* Ridge regression
* Elastic Net regression
* Logistic regression

A horizon-aware walk-forward validation framework was used.

For example, when predicting a 24-month outcome at time `t`, the model only trained on observations whose 24-month outcome would already have been known by time `t`.

This was done to avoid look-ahead bias.

### 3. Analog Forecasting

The project also tested historical analog models.

For each test month, the model found past months most similar to the current month based on market and macro features. It then averaged the future returns or downside outcomes of those analog months.

The project compared:

* Yahoo-only analogs
* Yahoo + FRED macro analogs
* Historical baseline

### 4. Monte Carlo Simulation

A Monte Carlo simulation was built using empirical 24-month historical paths.

The simulation combined:

* All historical paths
* Current-similar analog paths
* Current regime paths

The simulated investment plan was:

* `$3,500` invested immediately
* `$170` added monthly
* 24-month horizon

### 5. Stress Testing

The project tested the investment plan under historical and synthetic stress scenarios, including:

* 2007 pre-GFC peak
* 2008 crisis
* 2011 euro debt / U.S. downgrade period
* 2018 Q4 selloff
* 2020 COVID crash
* 2021–2022 inflation bear market
* 2023 AI bull market
* Synthetic -10%, -20%, -30%, and -40% drawdown paths
* Melt-up-then-crash scenario

---

## Main Results

### Model Validation Result

The most important result:

> The simple historical baseline beat the machine learning models on almost every target.

This was true for:

* 12-month return
* 24-month return
* 12-month max drawdown
* 24-month max drawdown
* Most downside probability targets

Adding FRED macro data did not materially improve out-of-sample predictive performance.

The implication is that short-horizon VOO forecasting has a low signal-to-noise ratio. More features and more model complexity did not produce a more reliable forecast.

---

## Latest Forecast Snapshot

**NOTE: The reproducible script pipeline uses the final Yahoo + FRED dataset, which begins in 2010 because it requires VOO history and all engineered macro features. This makes the automated Monte Carlo downside estimates more optimistic than a longer SPY-only history that includes 2007–2008. For investment interpretation, I rely on the full ipynb notebook research record and stress tests, not only the 2010+ pipeline estimate from run_all.py** Below is the result from the ipynb notebook as of 06/06/2026. 

Using the blended forecast framework, the model estimated:

| Metric                                        | Estimate |
| --------------------------------------------- | -------: |
| Expected 12-month return                      |  `+9.9%` |
| Expected 24-month return                      | `+23.3%` |
| Probability 12-month return is negative       |  `19.1%` |
| Probability 24-month return is negative       |  `10.0%` |
| Expected max drawdown over next 12 months     | `-11.6%` |
| Expected max drawdown over next 24 months     | `-17.1%` |
| Probability of -10% drawdown within 12 months |  `46.4%` |
| Probability of -20% drawdown within 12 months |  `10.9%` |
| Probability of -30% drawdown within 24 months |   `9.3%` |

These estimates should not be interpreted as precise predictions. They are best understood as a risk map.

---

## Monte Carlo Results

For the investment plan:

* Initial investment: `$3,500`
* Monthly contribution: `$170`
* Total 24-month contribution: `$7,580`

The Monte Carlo simulation estimated:

| Metric                                            |    Result |
| ------------------------------------------------- | --------: |
| Median ending value                               |  `$8,960` |
| Mean ending value                                 |  `$8,958` |
| 10th percentile ending value                      |  `$7,483` |
| 90th percentile ending value                      | `$10,444` |
| Median ending gain                                |  `$1,380` |
| Probability account ends below contributions      |   `10.5%` |
| Probability VOO price is lower after 24 months    |    `9.7%` |
| Probability of -10% VOO drawdown during 24 months |   `64.3%` |
| Probability of -20% VOO drawdown during 24 months |   `21.2%` |
| Probability of -30% VOO drawdown during 24 months |    `9.1%` |

The key insight:

> Ending negative over 24 months was relatively low probability in the simulation, but experiencing a scary drawdown during the journey was very normal.

---

## Stress Test Results

The worst historical stress scenario tested was starting near the 2007 pre-GFC peak.

| Scenario                       | VOO 24m Return | Max Drawdown | Ending Value | Gain/Loss |
| ------------------------------ | -------------: | -----------: | -----------: | --------: |
| Historical 2007 pre-GFC peak   |       `-29.8%` |     `-50.8%` |     `$6,452` | `-$1,128` |
| Synthetic 1973-style slow bear |       `-20.0%` |     `-40.0%` |     `$7,092` |   `-$488` |
| Synthetic melt-up then crash   |        `-3.8%` |     `-30.0%` |     `$7,267` |   `-$313` |
| Historical 2008 crisis         |       `-14.4%` |     `-41.8%` |     `$7,390` |   `-$190` |
| Base case                      |       `+23.3%` |       `0.0%` |     `$8,875` | `+$1,295` |
| Historical 2023 AI bull        |       `+52.2%` |      `-8.3%` |    `$10,526` | `+$2,946` |

The stress tests show that even with monthly contributions, a severe bear-market sequence can produce a negative 24-month result.

---

## Final Investment Policy Output

The final policy zone as of 06/06/2026 was:

> GREEN

The policy recommendation was:

1. Continue the `$170/month` VOO contribution plan.
2. Do not over-optimize monthly timing.
3. Do not panic sell during normal drawdowns.
4. Avoid adding extra lump sum at all-time highs unless it is part of a long-term allocation plan.
5. Use extra cash only through predefined drawdown triggers.
6. Re-run the model after major changes, especially if VOO falls by -10%, -20%, or -30%.

---

## What Worked

### 1. Historical Baseline

The historical baseline was surprisingly hard to beat. It was simple, stable, and generally more reliable than the more complex models.

### 2. Monte Carlo Simulation

Monte Carlo was useful because it translated market uncertainty into the actual investment plan.

It answered practical questions such as:

* What is the chance the account ends below contributions?
* What is the chance I experience a -20% drawdown?
* What does a bad 24-month path look like?

### 3. Stress Testing

Stress testing was valuable because it made downside risk concrete.

Instead of thinking abstractly about “market crash risk,” the project quantified possible account outcomes under known historical and synthetic stress scenarios.

---

## What Did Not Work

### 1. Short-Term Return Prediction

The project did not produce a high-confidence VOO return prediction model.

Ridge regression, Elastic Net, logistic regression, and analog models generally failed to beat historical baselines out-of-sample.

### 2. Adding More Macro Features

FRED data improved the richness of the dataset, but it did not materially improve out-of-sample predictive performance in the tested models.

This suggests the issue was not simply “missing macro data.” The problem is likely that 12- to 24-month equity returns are noisy and difficult to forecast with a small monthly dataset.

---

## Recommended Next Research Directions

### 1. Valuation-Based Long-Horizon Model

The most promising next improvement would be adding valuation features, such as:

* Shiller CAPE
* S&P 500 earnings yield
* Forward P/E
* Equity risk premium
* Profit margins
* Real yields
* Market cap to GDP

Although these may be more useful for 5- to 10-year return expectations than 12- to 24-month forecasts.

### 2. Allocation Model Instead of Return Forecasting

A more practical next project would be to answer:

* Should I be 100% VOO?
* Should I hold some Treasury bills?
* How much crash cash should I keep?
* When should extra cash be deployed?

This may be more actionable than predicting exact VOO returns.

### 3. Risk-Regime Model

Instead of predicting returns, focus on predicting risk regimes:

* Probability of -20% drawdown
* Probability of recession-like market stress
* Probability of trend breakdown
* Probability that VOO falls below its 10-month moving average

Risk may be more predictable than exact returns.

---

## Technical Notes

### Avoiding Look-Ahead Bias

The project used horizon-aware training.

For a 24-month target at date `t`, only observations with outcomes known by `t` were used for training. This prevents the model from training on future information.

### Why SPY Was Used

VOO has a shorter live history. SPY has longer adjusted-price history and tracks the same underlying S&P 500 exposure closely enough for this research purpose.

### Why FRED Data Was Lagged

Many macro data series are released with delays. To reduce look-ahead bias, FRED features were lagged by one month.

### Why Historical Baselines Matter

Any model that cannot beat a historical average is not adding forecasting value. This project treated the historical baseline as the main benchmark.

---

## Disclaimer

This project is for research and education only. It is not financial advice.

The model does not guarantee future returns. Historical data, analogs, and simulations can help with discipline and risk awareness, but they cannot remove market uncertainty.
