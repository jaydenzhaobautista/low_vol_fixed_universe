# BEM 104 — Rebalancing frequency and low-volatility portfolios

## Research question
Does increasing the rebalancing frequency of an equally weighted low-volatility U.S. equity portfolio reduce realized annualized volatility? Secondary outcomes: Sharpe ratio using daily Treasury bill returns and realized portfolio turnover. **Transaction costs are excluded.**

## Paper comparison
van Vliet (2017), *Low Volatility Needs Little Trading*, reviews low-volatility holdings monthly while changing the **sell threshold**. This experiment fixes the top-50 stock selection rule and varies **how often the entire portfolio is reconstituted**. They are different interventions, so do not describe this as an exact replication.

## Run on your laptop or in Jupyter

1. Install Python 3.10+ and packages: `python -m pip install yfinance pandas numpy matplotlib notebook`.
2. Unzip the project. Open `low_vol_backtest.ipynb` in Jupyter and run its cells **or** run `python low_vol_backtest.py` from the same folder.
3. The program downloads daily dividend/split-adjusted closes from Yahoo Finance (2011-01-01 through 2025-12-31, inclusive), cleans them, and evaluates 2015–2025. Output appears in `results/`.
4. A network connection is necessary. Yahoo may rate-limit requests; retry or save your own downloaded data CSV and call `python low_vol_backtest.py --csv your_file.csv`. Input CSV needs dates as index and tickers (including `SPY`) as columns.
5. `python validate_backtest.py` independently checks the computational pipeline using **synthetic** data; its numerical results must not be reported as historical evidence.

## Design specifics
- Fixed S&P 500 candidate universe defined in the script. Eligibility at a rebalance requires a complete volatility lookback. Survivorship and possible selection bias are serious limitations, not corrected here.
- Initial portfolio formed December 31, 2014; 50 lowest historical-volatility stocks, equal weights.
- Historical volatility = standard deviation of last 756 daily simple returns, computed using data through **the previous close** at every rebalance.
- Prices are adjusted close. Rankings use data through t-1 and trades are hypothetically executed at t close, affecting returns from t+1 onward. Real-world execution slippage/costs not modeled.
- Every schedule forms the same initial portfolio. Complete reconstitution resets the 50 holdings to equal weight on month-end closes: monthly (12), quarterly (4), semiannual (2), annual (1). Between rebalances weights drift with buy-and-hold returns.
- At each trade, single-counted turnover = one-half sum of absolute pre-/post-trade weight changes. Initial purchase is excluded from reported turnover.
- S&P 500 proxy is `SPY` adjusted price (not an exact S&P 500 total return index).
- The main Sharpe estimate is √252 times mean daily excess return divided by the sample standard deviation of daily excess returns. Each strategy and SPY use the same date-matched risk-free return. The zero-rate Sharpe is reported alongside it for sensitivity. Realized portfolio volatility uses raw returns.
- `fama_french_daily_rf_2015_2025.csv` contains the 2015–2025 `RF` column, in daily percent units, from the [Fama/French 3 Factors daily CSV](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip) (September 2026 CRSP data vintage). The source uses Ibbotson Associates through May 2024 and the ICE BofA US 1-Month Treasury Bill Index starting June 2024. The backtest divides the published percentages by 100 before subtracting them.

## Tests
- **A (risk effect)**: Difference in annualized portfolio volatility (Annual minus Monthly), in percentage points. Paired *circular moving-block bootstrap* with 21-day blocks and 2,000 draws gives a descriptive 95% confidence interval. Resampling return histories is an approximation for uncertainty conditional on the realized strategy paths; it does not re-estimate signals or rerun the trading rules in every resample.
- **B (practical significance)**: Compare all four realized volatilities, relative SPY risk reductions, and Sharpe ratios. Economic importance should be assessed in percentage points of volatility; no transaction-cost comparison is made.
- **C (diminishing benefits)**: Compare consecutive increases in volatility reduction divided by extra scheduled rebalances per year; also scatterplot actual realized annual turnover versus volatility reduction. With four strategies these are **descriptive**, not a statistically well-identified concavity estimate.

## Outputs
- `summary.csv` — annualized return, vol, relative SPY vol reduction, Sharpe, and turnover.
- `test_a_bootstrap.csv` — annual-minus-monthly volatility and bootstrap CI.
- `test_c_marginal_benefits.csv` — incremental comparisons.
- `daily_strategy_returns.csv` — time-series returns for the four strategies plus SPY.
- `rebalance_events.csv` — reconstitution dates and actual single-counted turnover.
- `figure_1_frequency_vs_volatility.png` — primary outcome.
- `figure_2_turnover_vs_volatility.png` — comparison to paper.
- `figure_3_growth_of_100.png` — cumulative returns.

## Limitations
- Historical universe membership/delisted stock returns are not recovered; selection on today's survivors can bias comparisons.
- The same complete-reconstitution policy changes both stock memberships and weight normalization. This design tests the *overall* frequency policy, not just switching frequency for stock replacement holding weight management fixed.
- SPY is an ETF with fund fee and tracking features; it is a convenient market proxy, not the exact paper benchmark.
- The sample contains only one long historical path. Calendar anchoring (e.g., December vs June for annual rebalancing), market regimes, and volatility lookback sensitivity are worthwhile later robustness tests.
- The adjusted-close execution convention is stylized; transaction costs and slippage are omitted intentionally.

AI usage should be disclosed as required by the course. Students should review and understand the code and its limitations before submitting.


## Fixed-universe robustness checks
The notebook runs the baseline first and reuses its cached adjusted closes for the lookback checks. The 252-, 504-, and 756-day lookbacks use the same candidate universe and trading dates. Each lookback exports `test_d_benchmark_comparison.csv` with both Sharpe estimates and both differences versus SPY. The pooled comparisons appear in `robustness_results/all_lookbacks_benchmark_comparison.csv` and the strategy summaries in `robustness_results/all_lookbacks_summary.csv`. To reproduce the checks from saved prices, use:

```python
import pandas as pd
from low_vol_backtest import run_robustness
prices = pd.read_csv('robustness_results/shared_adjusted_closes.csv', index_col=0, parse_dates=True)
robustness_df, details = run_robustness(prices=prices, output='robustness_recheck')
```

If Yahoo has a transient failure, the missing ticker is still excluded from the shared universe; this guarantees *consistency between lookbacks*, not completeness of historical Yahoo Finance data. For a better universe, retry the one initial download until the coverage audit is satisfactory, then freeze the CSV.
