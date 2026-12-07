"""Self-contained synthetic unit/smoke test; NOT real-world financial results."""
from pathlib import Path
import numpy as np, pandas as pd
from low_vol_backtest import TICKERS, clean_prices, backtest, summary_table, bootstrap_test_a, test_c, make_plots

def main():
    rng = np.random.default_rng(123)
    days = pd.bdate_range('2011-01-03','2025-12-31')
    n = len(days)
    m = len(TICKERS)
    common = rng.normal(0.00028,0.009,size=(n,1))
    noise = rng.normal(0,1,size=(n,m)) * np.linspace(0.004,0.03,m)
    log_returns = 0.00004 + .7*common + noise
    data = 100*np.exp(np.cumsum(log_returns,axis=0))
    spy = 100*np.exp(np.cumsum(common[:,0],axis=0))
    df = pd.DataFrame(data,index=days,columns=TICKERS)
    df['SPY'] = spy
    equity, bench = clean_prices(df)
    ret, ev, _ = backtest(equity,bench)
    # Synthetic weekdays include exchange holidays. Supply a matching test rate.
    table = summary_table(ret, ev, pd.Series(0.0001, index=ret.index))
    boot = bootstrap_test_a(ret,n_boot=150)
    marg = test_c(table)
    assert len(ret) > 2500
    assert ret.notna().all().all()
    assert len(table)==4 and len(marg)==4
    assert all(table['Annual turnover (%)'] >= 0)
    assert table.loc['Annual','Annual turnover (%)'] <= 100.01
    assert boot['CI_low_pp'] <= boot['CI_high_pp']
    assert len(ev.loc[ev.frequency == 'Annual']) == 10
    assert ev.date.lt(ret.index[-1]).all()
    assert len(ev.loc[ev.frequency == 'Monthly']) > 120
    output = Path(__file__).parent / 'validation_only_synthetic'
    output.mkdir(exist_ok=True)
    make_plots(ret,table,output)
    print('PASS: full synthetic smoke test. These are ARTIFICIAL DATA, NOT historical results.')
    print(table.round(2).to_string())
    print(boot)
if __name__=='__main__': main()
