"""BEM 104: Low-volatility portfolios under four rebalancing frequencies.

Run:
    pip install yfinance pandas numpy matplotlib
    python low_vol_backtest.py
    python low_vol_backtest.py --test-d  # reuse saved daily returns

The script downloads adjusted Yahoo Finance prices, exports backtest tables and plots,
and performs paired moving-block bootstrap inference. No transaction costs are used.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Fixed S&P 500 constituent snapshot retrieved 2026-11-22 from
# https://github.com/datasets/s-and-p-500-companies/blob/main/data/constituents.csv
# Keep all indexed share classes and convert dotted symbols to Yahoo's hyphens.
# Applying this later membership to 2015–2025 introduces survivorship and
# index-membership look-ahead bias. The volatility signal itself is lagged.
TICKERS = """
A AAPL ABBV ABNB ABT ACGL ACN ADBE ADI ADM ADP ADSK AEE AEP AES AFL AIG AIZ AJG AKAM
ALB ALGN ALL ALLE AMAT AMCR AMD AME AMGN AMP AMT AMZN ANET AON AOS APA APD APH APO
APP APTV ARE ARES ATO AVGO AVY AWK AXON AXP AZO BA BAC BALL BAX BBY BDX BE BEN BF-B
BG BIIB BKNG BKR BLK BMY BNY BR BRK-B BRO BSX BX BXP C CAH CARR CASY CAT CB CBOE CBRE
CCI CCL CDNS CDW CEG CF CFG CHD CHRW CHTR CI CIEN CINF CL CLX CMCSA CME CMG CMI CMS
CNC CNP COF COHR COIN COO COP COR COST CPAY CPRT CPT CRH CRL CRM CRWD CSCO CSGP CSX
CTAS CTSH CVNA CVS CVX D DAL DASH DD DDOG DE DECK DELL DG DGX DHI DHR DIS DLR DLTR
DOC DOV DOW DPZ DRI DTE DUK DVA DVN DXCM EBAY ECHO ECL ED EFX EG EIX EL ELV EME EMR
EOG EQIX EQT ERIE ES ESS ETN ETR EVRG EW EXC EXE EXPD EXPE EXR F FANG FAST FCX FDS
FDX FDXF FE FERG FFIV FICO FIS FISV FITB FIX FLEX FOX FOXA FRT FSLR FTNT FTV GD GDDY
GE GEHC GEN GEV GILD GIS GL GLW GM GNRC GOOG GOOGL GPC GPN GRMN GS GWW HAL HAS HBAN
HCA HD HIG HII HLT HON HONA HOOD HPE HPQ HRL HSIC HST HSY HUBB HUM HWM IBKR IBM ICE
IDXX IEX IFF ILMN INCY INTC INTU INVH IP IQV IR IRM ISRG IT ITW IVZ J JBHT JBL JCI
JKHY JNJ JPM KDP KEY KEYS KHC KIM KKR KLAC KMB KMI KO KR L LDOS LEN LH LHX LII LIN
LITE LLY LMT LNT LOW LRCX LULU LUV LVS LYB LYV MA MAA MAR MAS MCD MCHP MCK MCO MDLZ
MDT MET META MGM MKC MLM MMM MNST MO MOS MPC MPWR MRK MRNA MRSH MRVL MS MSCI MSFT MSI
MTB MTD MU NCLH NDAQ NDSN NEE NEM NFLX NI NKE NOC NOW NRG NSC NTAP NTRS NUE NVDA NVR
NWS NWSA NXPI O ODFL OKE OKTA OMC ON ORCL ORLY OTIS OXY P PANW PAYX PCAR PCG PEG PEP
PFE PFG PG PGR PH PHM PKG PLD PLTR PM PNC PNR PNW PODD PPG PPL PRU PSA PSX PTC PWR
PYPL Q QCOM RCL RDDT REG REGN RF RJF RL RMD ROK ROL ROP ROST RSG RTX RVTY SBAC SBUX
SCHW SHW SJM SKYD SLB SMCI SNA SNDK SNPS SO SOLV SPG SPGI SRE STE STLD STT STX STZ SW
SWK SWKS SYF SYK SYY T TDG TDY TECH TEL TER TFC TGT TJX TKO TMO TMUS TPL TPR TRGP
TRMB TROW TRV TSCO TSLA TSN TT TTWO TWLO TXN TXT TYL UAL UBER UDR UHS ULTA UNH UNP
UPS URI USB V VEEV VICI VLO VLTO VMC VMRK VRSK VRSN VRT VRTX VST VTR VTRS VYLR VZ WAB
WAT WDAY WDC WEC WELL WFC WM WMB WMT WRB WSM WST WTW WY WYNN XEL XOM XYL XYZ YUM ZBH
ZBRA ZTS
""".split()

START_DOWNLOAD = '2011-12-01'  # December buffer for 756 prior returns at formation
TEST_START = '2015-01-01'
TEST_END = '2025-12-31'
DOWNLOAD_END_EXCLUSIVE = '2026-01-01'
LOOKBACK = 756
N_HOLDINGS = 50
TRADING_DAYS = 252
FREQUENCIES = {'Monthly':12, 'Quarterly':4, 'Semiannual':2, 'Annual':1}


def download_prices(output_dir, csv=None):
    """Load adjusted closes from an explicit CSV, the local cache, or Yahoo."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = output_dir / 'sp500_adjusted_closes_2011-12_to_2025.csv'
    if csv is not None or cache.is_file():
        source = Path(csv) if csv is not None else cache
        print(f'Loading adjusted closes from {source}')
        return pd.read_csv(source, index_col=0, parse_dates=True)

    import yfinance as yf

    def fetch(symbols):
        data = yf.download(
            tickers=symbols, start=START_DOWNLOAD, end=DOWNLOAD_END_EXCLUSIVE,
            interval='1d', auto_adjust=True, group_by='column',
            threads=8, progress=False, timeout=10,
        )
        if data.empty:
            return pd.DataFrame()
        if isinstance(data.columns, pd.MultiIndex):
            return data['Close']
        return data[['Close']].rename(columns={'Close': symbols[0]})

    benchmark = fetch(['SPY'])
    if benchmark.empty or benchmark['SPY'].dropna().empty:
        raise RuntimeError('Yahoo returned no SPY data. Retry later or supply --csv PATH.')

    requested = TICKERS + ['SPY']
    print(f'Downloading adjusted daily closes for {len(TICKERS)} equities...')
    batches = [fetch(TICKERS[i:i + 50]) for i in range(0, len(TICKERS), 50)]
    prices = pd.concat([benchmark, *batches], axis=1).reindex(columns=requested)
    failed = prices.columns[prices.isna().all()].tolist()
    if failed:
        print(f'Retrying {len(failed)} symbols with no observations...')
        retries = [fetch(failed[i:i + 20]) for i in range(0, len(failed), 20)]
        prices = prices.combine_first(pd.concat(retries, axis=1))
    prices = prices.sort_index()
    clean_prices(prices)  # Reject unusable downloads before caching them.
    temporary = cache.with_suffix('.tmp')
    prices.to_csv(temporary, index_label='Date')
    temporary.replace(cache)
    return prices


def clean_prices(prices):
    """Keep the fixed candidate universe and leave price gaps unfilled."""
    prices = prices.copy()
    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None).normalize()
    if not prices.index.is_unique or not prices.columns.is_unique:
        raise ValueError('Price dates and ticker columns must be unique.')
    prices = prices.sort_index().loc[START_DOWNLOAD:TEST_END].astype(float)
    prices = prices.where(np.isfinite(prices) & prices.gt(0))
    if 'SPY' not in prices or prices['SPY'].dropna().empty:
        raise ValueError('SPY observations missing. Check Yahoo access or supply --csv PATH.')
    # A date observed for any requested symbol must have a benchmark close.
    prices = prices.reindex(columns=TICKERS + ['SPY']).dropna(how='all')
    benchmark = prices.pop('SPY')
    if benchmark.isna().any():
        date = benchmark.index[benchmark.isna()][0]
        raise ValueError(f'Missing SPY close on {date.date()}. Repair the price data.')
    if benchmark.index[0] > pd.Timestamp('2011-12-15') or benchmark.index[-1] < pd.Timestamp(TEST_END):
        raise ValueError('Adjusted closes must cover December 2011 through December 2025.')
    equity = prices.dropna(axis=1, how='all')
    if equity.shape[1] < N_HOLDINGS:
        raise ValueError(f'Only {equity.shape[1]} stocks have prices. Need at least {N_HOLDINGS}.')
    return equity, benchmark


def rebalance_dates(index):
    monthly_ends = index.to_series().groupby(index.to_period('M')).last()
    dates = pd.DatetimeIndex(monthly_ends.values)
    formation = dates[dates.to_period('M') == pd.Period('2014-12', freq='M')]
    if len(formation) != 1:
        raise ValueError('No December 2014 initial formation day.')
    return dates[dates >= formation[0]], formation[0]


def should_rebalance(dt, freq):
    if freq == 'Monthly': return True
    if freq == 'Quarterly': return dt.month in (3,6,9,12)
    if freq == 'Semiannual': return dt.month in (6,12)
    if freq == 'Annual': return dt.month == 12
    raise ValueError(freq)


def eligible_volatility(prices, volatility):
    """Mask prior-close volatility where an execution close is unavailable."""
    valid_close = prices.gt(0) & np.isfinite(prices)
    return volatility.where(valid_close & np.isfinite(volatility))


def rebalance_eligibility(prices, volatility, final_date):
    """One row per scheduled close, shared across the applicable strategies."""
    months, formation = rebalance_dates(prices.index)
    scheduled_vol = volatility.loc[months]
    eligible = eligible_volatility(prices.loc[months], scheduled_vol)
    return pd.DataFrame({
        'date': months,
        'status': [
            'Formation' if date == formation else
            'Skipped: final close' if date == final_date else 'Rebalanced'
            for date in months
        ],
        'scheduled_frequencies': [
            ', '.join(freq for freq in FREQUENCIES if should_rebalance(date, freq))
            for date in months
        ],
        'complete_history': scheduled_vol.notna().sum(axis=1).to_numpy(),
        'eligible_stocks': eligible.notna().sum(axis=1).to_numpy(),
    })


def backtest(prices, benchmark, lookback=LOOKBACK):
    """Close-to-close buy-and-hold returns, with after-close ranks lagged one day.

    Rank using trailing volatility known at close t-1. At close t,
    execute among ranked stocks that have a valid closing price. New holdings earn returns starting t+1.
    This is a practical end-of-day approximation, not actual execution modeling.
    """
    rets = prices.pct_change(fill_method=None)
    spy_ret = benchmark.pct_change(fill_method=None)
    # Missing prices invalidate both adjacent returns. Shift to exclude trade-day data.
    vol = rets.rolling(lookback, min_periods=lookback).std().shift(1) * np.sqrt(TRADING_DAYS)
    months, formation = rebalance_dates(prices.index)
    test_days = rets.loc[TEST_START:TEST_END].index
    # A trade at the final close would never earn an in-sample return.
    trade_dates = months[months < test_days[-1]]
    eligible = eligible_volatility(prices.loc[trade_dates], vol.loc[trade_dates])
    targets = {}
    for date, row in eligible.iterrows():
        ranked = row.dropna().sort_values(kind='stable').index[:N_HOLDINGS]
        if len(ranked) != N_HOLDINGS:
            raise ValueError(f'Only {len(ranked)} stocks eligible on {date.date()}; need {N_HOLDINGS}.')
        targets[date] = ranked
    results = {}
    events = []
    for freq in FREQUENCIES:
        weight = pd.Series(0.0, index=prices.columns)
        portfolio_returns = {}
        for date in rets.loc[formation:TEST_END].index:
            if date > formation:
                held = weight.gt(0)
                day_rets = rets.loc[date, held]
                if day_rets.isna().any():
                    missing = ', '.join(day_rets.index[day_rets.isna()])
                    raise ValueError(f'{freq}: missing held-stock return on {date.date()}: {missing}. '
                                     'Repair the price data before rerunning.')
                drifted = weight.loc[held] * (1 + day_rets)
                gross_return = float(drifted.sum())
                portfolio_returns[date] = gross_return - 1
                weight.loc[held] = drifted / gross_return
            if date in targets and should_rebalance(date, freq):
                ranked = targets[date]
                new_weight = pd.Series(0.0, index=weight.index)
                new_weight.loc[ranked] = 1.0 / N_HOLDINGS
                invested = new_weight[new_weight.gt(0)]
                if len(invested) != N_HOLDINGS or not np.allclose(invested, 0.02):
                    raise RuntimeError(f'Invalid rebalance weights on {date.date()}.')
                # Count turnover only after inception (common initial investment excluded).
                if date != formation:
                    turnover = float(0.5 * (new_weight - weight).abs().sum())
                    events.append({'frequency':freq, 'date':date, 'turnover':turnover,
                                   'added':len(set(ranked)-set(weight[weight.gt(0)].index)),
                                   'holdings':len(invested), 'weight_per_stock':invested.iloc[0]})
                weight = new_weight
        out = pd.Series(portfolio_returns, dtype=float)
        if not out.index.equals(test_days):
            raise ValueError(f'{freq} does not cover the common evaluation calendar.')
        if out.isna().any():
            raise ValueError(f'Missing portfolio return for {freq}')
        results[freq] = out
    all_returns = pd.DataFrame(results)
    all_returns['SPY'] = spy_ret.reindex(test_days)
    if all_returns.isna().any().any():
        raise ValueError('Missing benchmark returns in evaluation period.')
    return all_returns, pd.DataFrame(events), vol


def load_risk_free():
    """Load the Fama–French daily Treasury bill returns as decimal returns."""
    path = Path(__file__).with_name('fama_french_daily_rf_2015_2025.csv')
    return pd.read_csv(path, index_col='Date', parse_dates=True)['RF'] / 100


def _performance_metrics(returns, risk_free=None):
    if risk_free is None:
        risk_free = load_risk_free()
    risk_free = risk_free.reindex(returns.index)
    if not np.isfinite(risk_free.to_numpy()).all():
        raise ValueError('Missing or invalid daily risk-free returns on backtest dates.')
    years = len(returns) / TRADING_DAYS
    rows = []
    for _, r in returns.items():
        vol = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
        wealth = (1 + r).cumprod()
        cumulative_return = wealth.iloc[-1] - 1
        annual_return = wealth.iloc[-1] ** (1 / years) - 1
        drawdown = (wealth / wealth.cummax().clip(lower=1) - 1).min()
        excess = r - risk_free
        sharpe = {
            'Sharpe (daily RF)': np.sqrt(TRADING_DAYS) * excess.mean() / excess.std(ddof=1),
            'Sharpe (rf=0)': np.sqrt(TRADING_DAYS) * r.mean() / r.std(ddof=1),
        }
        rows.append({'Annualized return (%)':100*annual_return,
                     'Annualized vol (%)':100*vol,
                     **sharpe,
                     'Cumulative return (%)':100*cumulative_return,
                     'Maximum drawdown (%)':100*drawdown})
    return pd.DataFrame(rows, index=returns.columns)


def summary_table(returns, events, risk_free=None):
    years = len(returns) / TRADING_DAYS
    market_vol = returns['SPY'].std(ddof=1) * np.sqrt(TRADING_DAYS)
    metrics = _performance_metrics(returns[list(FREQUENCIES)], risk_free)
    sharpe_columns = metrics.columns[metrics.columns.str.startswith('Sharpe')]
    rows = []
    for freq in FREQUENCIES:
        row = metrics.loc[freq]
        vol = returns[freq].std(ddof=1) * np.sqrt(TRADING_DAYS)
        in_sample_trades = events.frequency.eq(freq) & events.date.lt(returns.index[-1])
        turnover = events.loc[in_sample_trades, 'turnover'].sum() / years
        rows.append({'Frequency':freq, 'Rebalances/year':FREQUENCIES[freq],
                     'Annualized return (%)':row['Annualized return (%)'],
                     'Annualized vol (%)':row['Annualized vol (%)'],
                     'Volatility reduction (%)':100*(1-vol/market_vol),
                     **row[sharpe_columns].to_dict(),
                     'Annual turnover (%)':100*turnover,
                     'Cumulative return (%)':row['Cumulative return (%)'],
                     'Maximum drawdown (%)':row['Maximum drawdown (%)']})
    return pd.DataFrame(rows).set_index('Frequency')


def bootstrap_test_a(returns, n_boot=2000, block_size=21, seed=2026):
    """Paired circular moving-block bootstrap for sigma_annual - sigma_monthly."""
    rng = np.random.default_rng(seed)
    x = returns[['Monthly', 'Annual']].to_numpy()
    n = len(x)
    observed = (x[:,1].std(ddof=1) - x[:,0].std(ddof=1))*np.sqrt(TRADING_DAYS)*100
    diffs = np.empty(n_boot)
    k = int(np.ceil(n/block_size))
    for b in range(n_boot):
        starts = rng.integers(0, n, k)
        idx = (starts[:,None] + np.arange(block_size)[None,:]) % n
        sample = x[idx.ravel()[:n]]
        diffs[b] = (sample[:,1].std(ddof=1)-sample[:,0].std(ddof=1))*np.sqrt(TRADING_DAYS)*100
    lo, hi = np.quantile(diffs, [0.025,0.975])
    return {'annual_minus_monthly_vol_pp':observed,
            'CI_low_pp':float(lo), 'CI_high_pp':float(hi),
            'bootstrap_n':n_boot, 'block_days':block_size}


def test_c(table):
    t = table.sort_values('Rebalances/year').copy()
    t['Incremental reduction (pp)'] = t['Volatility reduction (%)'].diff()
    t['Extra rebalances/year'] = t['Rebalances/year'].diff()
    t['Reduction pp / extra scheduled rebalance'] = (
        t['Incremental reduction (pp)']/t['Extra rebalances/year'])
    return t[['Rebalances/year','Volatility reduction (%)','Annual turnover (%)',
              'Incremental reduction (pp)','Extra rebalances/year',
              'Reduction pp / extra scheduled rebalance']]


def test_d(returns, risk_free=None):
    """Compare all portfolios on a single complete daily return panel."""
    portfolios = returns[[*FREQUENCIES, 'SPY']]
    if (len(portfolios) < 2 or not isinstance(portfolios.index, pd.DatetimeIndex)
            or portfolios.index.hasnans or not portfolios.index.is_unique
            or not portfolios.index.is_monotonic_increasing
            or not np.isfinite(portfolios.to_numpy()).all()):
        raise ValueError('Test D requires complete returns on unique, ordered trading dates.')
    table = _performance_metrics(portfolios, risk_free).rename_axis('Portfolio')
    table['Annualized return vs SPY (pp)'] = (
        table['Annualized return (%)'] - table.at['SPY', 'Annualized return (%)'])
    for label in ('daily RF', 'rf=0'):
        metric = f'Sharpe ({label})'
        table[f'Sharpe vs SPY ({label})'] = table[metric] - table.at['SPY', metric]
    return table


TEST_D_FIGURES = (
    'test_d_growth_of_100.png',
    'test_d_annualized_returns.png',
    'test_d_sharpe_ratios.png',
    'test_d_risk_return.png',
)


def _plot_test_d(returns, table, output_dir):
    from matplotlib.dates import DateFormatter, YearLocator
    from matplotlib.ticker import PercentFormatter, StrMethodFormatter

    colors = ['#0072B2', '#D55E00', '#009E73', '#8F58A3', '#000000']

    def save(fig, ax, filename, grid_axis):
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis=grid_axis, alpha=.22)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=300, facecolor='white')
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    growth = 100 * (1 + returns[table.index]).cumprod()
    growth.loc[pd.Timestamp(TEST_START) - pd.Timedelta(days=1)] = 100
    growth = growth.sort_index()
    for name, color in zip(table.index, colors):
        ax.plot(growth.index, growth[name], label=name, color=color,
                linestyle='--' if name == 'SPY' else '-', linewidth=1.7)
    ax.set(title='Growth of $100 invested, 2015–2025', ylabel='Portfolio value')
    ax.set_xlim(growth.index[0], growth.index[-1])
    ax.xaxis.set_major_locator(YearLocator())
    ax.xaxis.set_major_formatter(DateFormatter('%Y'))
    ax.yaxis.set_major_formatter(StrMethodFormatter('${x:,.0f}'))
    ax.legend(frameon=False, ncol=2)
    save(fig, ax, TEST_D_FIGURES[0], 'y')

    fig, ax = plt.subplots(figsize=(8, 4.7))
    bars = ax.bar(table.index, table['Annualized return (%)'], color=colors, width=.64)
    ax.bar_label(bars, fmt='%.2f%%', padding=4)
    ax.margins(y=.15)
    ax.set(title='Annualized geometric return', ylabel='Return')
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    save(fig, ax, TEST_D_FIGURES[1], 'y')

    fig, ax = plt.subplots(figsize=(8, 4.7))
    positions = np.arange(len(table))
    for metric, label, offset, color in (
        ('Sharpe (daily RF)', 'Daily Treasury bill return', -.18, '#0072B2'),
        ('Sharpe (rf=0)', 'Zero risk-free rate', .18, '#999999'),
    ):
        bars = ax.bar(positions + offset, table[metric], width=.36, label=label, color=color)
        ax.bar_label(bars, fmt='%.3f', padding=3)
    ax.set_xticks(positions, table.index)
    ax.set(title='Annualized Sharpe ratio', ylabel='Sharpe ratio')
    ax.margins(y=.22)
    ax.legend(frameon=False)
    save(fig, ax, TEST_D_FIGURES[2], 'y')

    # Separate labels for the four strategies that cluster on the left.
    fig, ax = plt.subplots(figsize=(8, 5))
    for (name, row), color, offset in zip(
        table.iterrows(), colors, [(-8, 23), (20, -19), (26, 7), (8, 19), (-8, 10)]
    ):
        x, y = row['Annualized vol (%)'], row['Annualized return (%)']
        ax.scatter(x, y, color=color, s=48)
        ax.annotate(name, (x, y), xytext=offset, textcoords='offset points',
                    ha='right' if offset[0] < 0 else 'left', va='center', color=color,
                    arrowprops={'arrowstyle': '-', 'color': color, 'shrinkB': 5})
    ax.margins(x=.22, y=.16)
    ax.set(title='Annualized risk and return', xlabel='Annualized volatility',
           ylabel='Annualized geometric return')
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    save(fig, ax, TEST_D_FIGURES[3], 'both')


def run_test_d(output='results', csv=None):
    """Export Test D from saved returns, or construct them if the cache is absent."""
    output_dir = Path(output)
    cache = output_dir / 'daily_strategy_returns.csv'
    if cache.is_file() and csv is None:
        returns = pd.read_csv(cache, index_col=0, parse_dates=True, float_precision='round_trip')
    else:
        prices = download_prices(output_dir, csv)
        equity, benchmark = clean_prices(prices)
        returns, _, _ = backtest(equity, benchmark)
        if csv is None:
            returns.to_csv(cache)

    table = test_d(returns)
    table.to_csv(output_dir / 'test_d_benchmark_comparison.csv')
    _plot_test_d(returns, table, output_dir)

    strategies = table.loc[list(FREQUENCIES)]
    for metric, label in (('Annualized return vs SPY (pp)', 'annualized return'),
                          ('Sharpe vs SPY (daily RF)', 'Sharpe ratio using daily Treasury bill returns'),
                          ('Sharpe vs SPY (rf=0)', 'Sharpe ratio using a zero risk-free rate')):
        winners = strategies.index[strategies[metric] > 0]
        print(f'Beat SPY on {label}: {", ".join(winners) or "None"}.')
    drawdown = table['Maximum drawdown (%)']
    smallest = drawdown.max()
    print(f'Smallest maximum drawdown: {", ".join(drawdown.index[drawdown == smallest])} '
          f'({abs(smallest):.2f}% peak-to-trough loss).')
    strategy_drawdown = strategies['Maximum drawdown (%)']
    smallest_strategy = strategy_drawdown.max()
    closest = strategy_drawdown.index[np.isclose(
        strategy_drawdown, smallest_strategy, rtol=0, atol=1e-10)]
    print(f'Smallest maximum drawdown among low-volatility strategies: {", ".join(closest)} '
          f'({abs(smallest_strategy):.2f}% peak-to-trough loss).')
    lower_vol = strategies[strategies['Annualized vol (%)'] < table.at['SPY', 'Annualized vol (%)']]
    lower_return = lower_vol.index[lower_vol['Annualized return vs SPY (pp)'] < 0]
    print(f'{len(lower_return)} of {len(lower_vol)} strategies with lower volatility than SPY '
          'also had lower annualized returns.')
    print('These are descriptive comparisons. Test D does not test statistical significance.')
    return table


def make_plots(returns, table, output_dir):
    plt.rcParams.update({'figure.dpi':130, 'savefig.dpi':180})
    fig, ax = plt.subplots(figsize=(7.5,4.6))
    x = table.sort_values('Rebalances/year')
    ax.plot(x['Rebalances/year'], x['Annualized vol (%)'], 'o-', linewidth=1.8)
    ax.set_xticks([1,2,4,12]); ax.set_xticklabels(['Annual (1)','Semiannual (2)','Quarterly (4)','Monthly (12)'])
    ax.set_xlabel('Rebalances per year'); ax.set_ylabel('Realized annualized volatility (%)')
    ax.set_title('Realized volatility by rebalancing frequency'); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(output_dir/'figure_1_frequency_vs_volatility.png'); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5,4.6))
    ax.bar(x.index, x['Annual turnover (%)'])
    ax.set_xlabel('Rebalancing frequency')
    ax.set_ylabel('Annualized turnover (%)')
    ax.set_title('Annualized turnover by rebalancing frequency')
    ax.grid(axis='y', alpha=.25)
    fig.tight_layout()
    fig.savefig(output_dir / 'figure_2_frequency_vs_turnover.png')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8,4.6))
    growth = 100*(1+returns).cumprod()
    growth.loc[pd.Timestamp('2014-12-31')] = 100
    growth.sort_index().plot(ax=ax, linewidth=1.3)
    ax.set_ylabel('Wealth from $100 (total return proxy)'); ax.set_xlabel('Date')
    ax.set_title('Cumulative growth of $100: 2015–2025'); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(output_dir/'figure_3_growth_of_100.png'); plt.close(fig)


def run(csv=None, output='results', bootstraps=2000, lookback=LOOKBACK, prices=None):
    """Run one specification. Supply `prices` to reuse the same download."""
    output_dir = Path(output); output_dir.mkdir(exist_ok=True, parents=True)
    if prices is not None and csv is not None:
        raise ValueError('Supply prices or csv, not both.')
    if prices is None:
        prices = download_prices(output_dir, csv)
    equity, benchmark = clean_prices(prices)
    print(f'Universe tickers with price observations: {equity.shape[1]} / {len(TICKERS)}')
    unavailable = sorted(set(TICKERS) - set(equity.columns))
    print('No historical observations:', ', '.join(unavailable) or 'none')
    gaps = (equity.isna() & equity.notna().cummax()).sum()
    gaps = gaps[gaps.gt(0)]
    print('Missing closes after first observation (symbol: count):',
          ', '.join(f'{symbol}: {count}' for symbol, count in gaps.items()) or 'none')
    equity.columns.to_series().to_csv(output_dir/'eligible_tickers.csv', index=False, header=['ticker'])
    returns, events, volatility = backtest(equity, benchmark, lookback=lookback)
    eligibility = rebalance_eligibility(equity, volatility, returns.index[-1])
    eligibility.to_csv(output_dir / 'rebalance_eligibility.csv', index=False)
    counts = eligibility['eligible_stocks']
    print(f'Eligible stocks across {len(counts)} scheduled closes '
          f'(including formation and the untraded final close): '
          f'minimum {counts.min()}, maximum {counts.max()}, average {counts.mean():.2f}')
    table = summary_table(returns, events)
    boot = bootstrap_test_a(returns,n_boot=bootstraps)
    marg = test_c(table)
    returns.to_csv(output_dir/'daily_strategy_returns.csv')
    events.to_csv(output_dir/'rebalance_events.csv', index=False)
    table.to_csv(output_dir/'summary.csv')
    marg.to_csv(output_dir/'test_c_marginal_benefits.csv')
    pd.Series(boot).to_csv(output_dir/'test_a_bootstrap.csv', header=['value'])
    make_plots(returns,table,output_dir)
    print('\nRESULTS (percent units where indicated):\n',table.round(3).to_string())
    print('\nTEST A: sigma(annual) - sigma(monthly), percentage points:\n', boot)
    print('\nTEST C marginal benefits:\n',marg.round(3).to_string())
    print('\nResults saved to:', output_dir.resolve())
    return table, boot, marg


LOOKBACK_SHARPE_FIGURE = 'all_lookbacks_sharpe_ratios.png'


def plot_lookback_sharpe(comparison, output_dir):
    """Plot both annualized Sharpe estimates from the combined benchmark table."""
    panels = list(comparison.groupby(level='Lookback', sort=False))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.65 * len(panels) + 1, 4.1),
                             sharex=True, sharey=True, squeeze=False)
    for ax, (lookback, table) in zip(axes[0], panels):
        portfolios = table.index.get_level_values('Portfolio')
        positions = np.arange(len(portfolios))
        daily = table['Sharpe (daily RF)']
        zero = table['Sharpe (rf=0)']
        ax.hlines(positions, daily, zero, color='#C2CBD3', linewidth=1.5, zorder=2)
        ax.scatter(daily, positions, color='#0072B2', s=48, zorder=3,
                   label='Daily Treasury bill return')
        ax.scatter(zero, positions, color='#994B00', s=42, marker='D', zorder=3,
                   label='Zero risk-free rate')
        ax.set(title=f'{lookback}-day lookback', yticks=positions, yticklabels=portfolios)
        ax.grid(axis='x', alpha=.22)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
        ax.margins(x=.14, y=.20)
    axes[0, 0].invert_yaxis()
    fig.suptitle('Annualized Sharpe ratios across lookback windows', fontsize=14)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False)
    fig.tight_layout(rect=(0, .10, 1, .91))
    fig.savefig(Path(output_dir) / LOOKBACK_SHARPE_FIGURE, dpi=200, facecolor='white')
    plt.close(fig)


def run_robustness(prices=None, csv=None, output='robustness_results', bootstraps=2000,
                   lookbacks=(252, 504, 756)):
    """Download/clean ONCE, hold the ticker universe fixed across all lookbacks.

    If `prices` is supplied, no network call is made. A single shared price
    CSV and ticker manifest are written for auditability/reproducibility.
    """
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    if prices is not None and csv is not None:
        raise ValueError('Supply prices or csv, not both.')
    if prices is None:
        prices = download_prices(root, csv=csv)
    equity, benchmark = clean_prices(prices)
    if max(lookbacks) > 756:
        raise ValueError('Lookbacks longer than 756 need additional pre-2015 data.')
    # Cleaned, shared input is the same for every simulation.
    shared = equity.copy()
    shared['SPY'] = benchmark
    shared.to_csv(root / 'shared_adjusted_closes.csv')
    pd.Series(equity.columns, name='ticker').to_csv(root / 'shared_eligible_tickers.csv', index=False)
    excluded = sorted(set(TICKERS) - set(equity.columns))
    print(f'ONE shared universe: {len(equity.columns)} stocks, {len(equity)} dates')
    print('Excluded from ALL lookbacks:', ', '.join(excluded) or '(none)')
    pieces = []
    benchmark_pieces = []
    details = {}
    risk_free = load_risk_free()
    for lookback in lookbacks:
        subdir = root / f'lookback_{lookback}'
        subdir.mkdir(exist_ok=True)
        returns, events, _ = backtest(equity, benchmark, lookback=lookback)
        table = summary_table(returns, events, risk_free)
        comparison = test_d(returns, risk_free)
        comparison.to_csv(subdir / 'test_d_benchmark_comparison.csv')
        benchmark_pieces.append(comparison)
        boot = bootstrap_test_a(returns, n_boot=bootstraps)
        marginal = test_c(table)
        returns.to_csv(subdir / 'daily_strategy_returns.csv')
        events.to_csv(subdir / 'rebalance_events.csv', index=False)
        table.to_csv(subdir / 'summary.csv')
        pd.Series(boot).to_csv(subdir / 'test_a_bootstrap.csv', header=['value'])
        marginal.to_csv(subdir / 'test_c_marginal_benefits.csv')
        make_plots(returns, table, subdir)
        temp = table.reset_index()
        temp.insert(0, 'Lookback', lookback)
        pieces.append(temp)
        details[lookback] = {'summary': table, 'test_a': boot, 'test_c': marginal,
                             'test_d': comparison}
        print(f'{lookback}-day lookback: annual − monthly volatility = '
              f'{boot["annual_minus_monthly_vol_pp"]:.3f} pp, '
              f'95% CI [{boot["CI_low_pp"]:.3f}, {boot["CI_high_pp"]:.3f}]')
    combined = pd.concat(pieces, ignore_index=True)
    combined.to_csv(root / 'all_lookbacks_summary.csv', index=False)
    comparison = pd.concat(benchmark_pieces, keys=lookbacks, names=['Lookback'])
    comparison.to_csv(root / 'all_lookbacks_benchmark_comparison.csv')
    plot_lookback_sharpe(comparison, root)
    return combined, details


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', help='Optional existing adjusted closes CSV (columns=tickers plus SPY)')
    parser.add_argument('--output', default='results', help='Folder for results')
    parser.add_argument('--bootstraps', type=int, default=2000)
    parser.add_argument('--test-d', action='store_true', help='Run the SPY comparison only')
    opts = parser.parse_args()
    if opts.test_d:
        run_test_d(output=opts.output, csv=opts.csv)
    else:
        run(csv=opts.csv,output=opts.output,bootstraps=opts.bootstraps)
