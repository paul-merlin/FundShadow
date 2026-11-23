"""Walkthrough of FundShadow on the synthetic fund of examples/data (written by examples/make_data.py).

Run: python examples/walkthrough.py

1. the investment strategy of the fund, from its executions in local currency;
2. its attribution: execution and holding PnL, static and timing PnL, by asset;
3. the liability side: two share classes, a management fee, a performance fee, the NAV;
4. the investor view: the share-portfolio of one share, whose PnL and fees explain the change of its NAV exactly;
5. the cost of investor flows: the flow-driven trades, the dilution they cause, and who bears it.
"""
from pathlib import Path

import pandas as pd

from fundshadow import COMPONENTS, PerformanceFee, ShareClass, decompose, run_fund, split_flows, timing_test
from fundshadow.portfolio import build_strategy
from fundshadow.share import share_fees, share_fraction, transpose

DATA = Path(__file__).resolve().parent / 'data'


def read(folder=DATA):
    def csv(name, **kwargs):
        return pd.read_csv(Path(folder) / '{}.csv'.format(name), **kwargs)
    indexed = dict(index_col='date', parse_dates=['date'])
    return dict(prices=csv('prices', **indexed), fx=csv('fx', **indexed),
                benchmark=csv('benchmark', **indexed)['level'],
                currencies=csv('currencies').set_index('asset')['currency'].to_dict(),
                executions=csv('executions', parse_dates=['timestamp']),
                corporate=csv('corporate', parse_dates=['date']), flows=csv('flows', parse_dates=['timestamp']))


def with_total(decomposition):
    """Components by asset, and their total."""
    total = decomposition.total[COMPONENTS].rename('Total').to_frame().T
    return pd.concat([decomposition.by_asset[COMPONENTS], total])


def main(folder=DATA, verbose=True):
    data = read(folder)

    def out(*args):
        if verbose:
            print(*args)

    def show(title, frame):
        out('\n== {}\n{}'.format(title, frame.astype(float).round(2).to_string()))

    # 1. the investment strategy, in euros: trades at their net price, settlement legs in pounds and francs, and the
    # fictitious trades of the dividend (a sale at the close of the ex-date) and of the split (none: a rescaling)
    dates = data['prices'].index
    strategy = build_strategy(data['executions'], data['prices'], data['fx'], data['currencies'], 'EUR', dates,
                              data['corporate'])
    trades = strategy.trades
    out('{} trades: {} executions, {} settlement legs, {} corporate action trades'.format(
        len(trades), int((~trades['fx_leg'] & ~trades['corporate']).sum()), int(trades['fx_leg'].sum()),
        int(trades['corporate'].sum())))

    # 2. the attribution of the fund: exact, additive over assets and over sub-periods
    fund = decompose(trades, strategy.closes, strategy.ratios)
    show('Investment strategy of the fund (EUR)', with_total(fund))
    test = timing_test(trades, strategy.closes, strategy.ratios)
    out('timing PnL {:.0f} EUR, share of random timings below it: {:.2f}'.format(test['observed'], test['p_lower']))

    # 3. the fund: class I in euros (0.70%), class R in dollars (1.50% and 20% of the outperformance over the
    # benchmark, indexed asset method)
    benchmark_usd = data['benchmark'] / data['fx']['USD']
    classes = [ShareClass('I', 'EUR', fee=0.007),
               ShareClass('R', 'USD', fee=0.015,
                          performance_fee=PerformanceFee(0.2, method='indexed', benchmark=benchmark_usd))]
    history = run_fund(strategy, data['flows'], classes, data['fx'], 'EUR')
    for name in ('I', 'R'):
        states = history.share_class(name)
        nav = states['nav'].dropna()
        out('class {}: NAV {:.2f} -> {:.2f}, management fees {:.0f} EUR, performance fee {:.0f} EUR'.format(
            name, nav.iloc[0], nav.iloc[-1], states['management_fee'].sum(), states['performance_fee'].sum()))

    # 4. one share of class I: its share-portfolio holds the fraction of the fund it owns, so the PnL of the
    # transposed strategy minus the fees charged to the share is the change of its NAV (Proposition 3)
    fraction = share_fraction(history, 'I')
    share = transpose(strategy, fraction)
    investor = decompose(share.trades, share.closes, share.ratios)
    states = history.share_class('I')
    nav = states['value'] / states['shares'] / states['fx']
    fees = share_fees(history, 'I').sum()
    show('Investment strategy of one share of class I (EUR)', with_total(investor))
    out('change of NAV {:.4f} = PnL {:.4f} - fees {:.4f} (gap {:.1e})'.format(
        nav.iloc[-1] - nav.iloc[0], investor.total['pnl_total'], fees,
        nav.iloc[-1] - nav.iloc[0] - investor.total['pnl_total'] + fees))

    # 5. the cost of flows: the trades driven by the flows of each centralisation (perfect basket), moved to a
    # flow-driven strategy which is empty after each centralisation; its loss is the dilution
    centralisations = history.centralisations()
    split = split_flows(strategy, centralisations)
    rows = {}
    for view in ('Fund (EUR)', 'One share of I (EUR)'):
        for label, part in (('Conviction', split.conviction), ('Flow-driven', split.flow_driven)):
            if view != 'Fund (EUR)':
                part = transpose(part, fraction)
            rows[(view, label)] = decompose(part.trades, strategy.closes, strategy.ratios).total[COMPONENTS]
    show('Conviction and flow-driven strategies', pd.DataFrame(rows).T)
    dilution = split.dilution().sum()
    absolute = centralisations['flow'].iloc[1:].abs().sum()
    out('dilution {:.0f} EUR on {:.1f} m EUR of net flows: implied swing factor {:.1f} bp'.format(
        dilution, absolute / 1e6, dilution / absolute * 1e4))
    return dict(strategy=strategy, fund=fund, history=history, investor=investor, fees=fees, nav=nav, split=split,
                dilution=dilution)


if __name__ == '__main__':
    main()
