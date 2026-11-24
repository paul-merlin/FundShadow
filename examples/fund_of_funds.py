"""A fund of funds whose target funds are valued at their NAV of the day before, on invented data.

Run: python examples/fund_of_funds.py

The fund is invented. It is valued daily in euros over 2022-2023 and invests in four target funds (European
equities, US equities in dollars, euro bonds, money market) and in a world equity ETF that pays a dividend twice a
year. The NAV of a target fund is published the next day, so the fund is valued with the NAV of the day before (a
price lag of one day), while its orders on the target funds are executed at the NAV of the day (forward pricing).
The ETF is listed and valued at its close of the day. The fund has small daily flows and a few large ones, and one
share class with a management fee and a performance fee over a hurdle.

1. the strategy, with the lag of the target funds;
2. its attribution by category, in the fund and for one share (Table 5 of the paper);
3. the cost of the flows: with the lag, the flow-driven orders gain or lose against the valuation of the day, so
   the dilution has either sign; valued without the lag, it is only the cost of the ETF trades;
4. one share: its PnL and its fees explain the change of its NAV exactly.
"""
import numpy as np
import pandas as pd

from fundshadow import COMPONENTS, PerformanceFee, ShareClass, aggregate, decompose, run_fund, split_flows
from fundshadow.portfolio import build_strategy
from fundshadow.share import share_fees, share_fraction, transpose

DATES = pd.bdate_range('2022-01-03', '2023-12-29')
TARGETS = {'EQ-EUROPE': ('EUR', 0.0003, 0.011), 'EQ-US': ('USD', 0.0004, 0.012), 'BOND-EUR': ('EUR', 0.0000, 0.003),
           'MONEY': ('EUR', 0.0001, 0.0002), 'ETF-WORLD': ('EUR', 0.0003, 0.010)}  # currency, drift, volatility
WEIGHTS = {'EQ-EUROPE': 0.3, 'EQ-US': 0.2, 'BOND-EUR': 0.25, 'MONEY': 0.1, 'ETF-WORLD': 0.15}
GROUPS = {'EQ-EUROPE': 'Equity funds', 'EQ-US': 'Equity funds', 'BOND-EUR': 'Bond and money market funds',
          'MONEY': 'Bond and money market funds', 'ETF-WORLD': 'ETF'}
LAGS = {asset: 1 for asset in TARGETS if asset != 'ETF-WORLD'}
BROKERAGE = 0.00015  # on the ETF, which trades at its close plus a spread
SPREAD = 0.0005


def market(rng):
    """NAVs of the target funds and closes of the ETF (local currency, the day they are set), its dividends, and
    the dollar."""
    n = len(DATES)
    common = rng.normal(0.0, 1.0, n)
    prices = {}
    for asset, (_, drift, volatility) in TARGETS.items():
        beta = 0.8 if volatility > 0.005 else 0.0
        shocks = beta * common + np.sqrt(1 - beta ** 2) * rng.normal(0.0, 1.0, n)
        prices[asset] = 100.0 * np.exp(np.cumsum(drift + volatility * shocks))
    prices = pd.DataFrame(prices, index=DATES)
    events = []
    for day in ('2022-06-15', '2022-12-14', '2023-06-14', '2023-12-13'):
        date = DATES[DATES.searchsorted(pd.Timestamp(day))]
        dividend = 0.008 * prices.at[date, 'ETF-WORLD']
        ratio = 1.0 + dividend / (prices.at[date, 'ETF-WORLD'] - dividend)
        prices.loc[date:, 'ETF-WORLD'] /= ratio
        events.append({'date': date, 'asset': 'ETF-WORLD', 'ratio': ratio, 'obtained': 1.0, 'cash': ratio})
    fx = pd.DataFrame({'EUR': 1.0, 'USD': 0.89 * np.exp(np.cumsum(rng.normal(0.0, 0.005, n)))}, index=DATES)
    return prices, fx, pd.DataFrame(events)


def simulate(seed=2):
    rng = np.random.default_rng(seed)
    prices, fx, corporate = market(rng)
    eur = prices * np.array([fx[TARGETS[a][0]].to_numpy() for a in TARGETS]).T  # value of a unit in euros

    # flows: launched with 150,000 shares at 100; small flows most days, and three large ones
    days = DATES[1:][rng.random(len(DATES) - 1) < 0.7]
    shares = np.round(rng.normal(0.0, 1.0, len(days)) * 150.0)
    large = rng.choice(len(days), 3, replace=False)
    shares[large] = [15000.0, -12000.0, 10000.0]
    flows = pd.concat([pd.DataFrame({'timestamp': [DATES[0]], 'share_class': 'A', 'delta_shares': [150000.0]}),
                       pd.DataFrame({'timestamp': days, 'share_class': 'A', 'delta_shares': shares})],
                      ignore_index=True)
    flows = flows[flows['delta_shares'] != 0]
    net_flow = flows.set_index('timestamp')['delta_shares'] * 100.0  # euros, roughly

    rows, units = [], dict.fromkeys(TARGETS, 0.0)
    level = 1.0
    for k, date in enumerate(DATES):
        if k:
            level *= 1 + float(np.mean(eur.iloc[k] / eur.iloc[k - 1] - 1))
        orders = {}
        if k == 0:
            orders = {a: 0.98 * net_flow[date] * w / eur.at[date, a] for a, w in WEIGHTS.items()}
        elif date in net_flow.index:  # the basket of the flow, at the NAV of the day
            total = sum(units[a] * eur.at[date, a] for a in TARGETS)
            orders = {a: 0.98 * net_flow[date] * level * units[a] / total for a in TARGETS if units[a]}
        if k and rng.random() < 0.05:  # a reallocation between two target funds
            sold, bought = rng.choice(list(TARGETS), 2, replace=False)
            amount = 0.03 * sum(units[a] * eur.at[date, a] for a in TARGETS)
            amount = min(amount, units[sold] * eur.at[date, sold])
            orders[sold] = orders.get(sold, 0.0) - amount / eur.at[date, sold]
            orders[bought] = orders.get(bought, 0.0) + amount / eur.at[date, bought]
        for asset, quantity in orders.items():
            quantity = float(np.round(quantity, 2))
            if quantity == 0:
                continue
            price = prices.at[date, asset]
            costs = 0.0
            if asset == 'ETF-WORLD':
                price *= 1 + np.sign(quantity) * SPREAD
                costs = abs(quantity) * price * BROKERAGE
            currency = TARGETS[asset][0]
            rows.append({'timestamp': date, 'asset': asset, 'quantity': quantity, 'price': price, 'costs': costs,
                         'settlement_currency': 'EUR', 'fx': fx.at[date, currency]})
            units[asset] += quantity
    executions = pd.DataFrame(rows)
    hurdle = pd.Series(1.0, index=DATES)
    return dict(prices=prices, fx=fx, corporate=corporate, flows=flows, executions=executions, hurdle=hurdle)


def run(data, lags):
    currencies = {asset: spec[0] for asset, spec in TARGETS.items()}
    strategy = build_strategy(data['executions'], data['prices'], data['fx'], currencies, 'EUR', DATES,
                              data['corporate'], lags=lags)
    classes = [ShareClass('A', 'EUR', fee=0.012,
                          performance_fee=PerformanceFee(0.1, method='indexed', hurdle=0.03))]
    return strategy, run_fund(strategy, data['flows'], classes, data['fx'], 'EUR')


def main(verbose=True, seed=2):
    def out(*args):
        if verbose:
            print(*args)

    data = simulate(seed)

    # 1-2. the strategy, with the NAVs of the day before, and its attribution in the fund and for one share
    strategy, history = run(data, LAGS)
    fund = decompose(strategy.trades, strategy.closes, strategy.ratios)
    fraction = share_fraction(history, 'A')
    share = transpose(strategy, fraction)
    investor = decompose(share.trades, share.closes, share.ratios)
    states = history.share_class('A')
    nav = states['value'] / states['shares']
    table = pd.concat({'Fund (EUR thousands)': aggregate(fund, GROUPS)['pnl_total'] / 1e3,
                       'One share (points of 100)': aggregate(investor, GROUPS)['pnl_total'] / nav.iloc[0] * 100},
                      axis=1)
    out('\n== Contributions by category\n' + table.round(2).to_string())
    by_component = aggregate(fund, GROUPS)[COMPONENTS]
    out('\n== Fund, by component (EUR)\n' + by_component.round(0).to_string())

    # 3. the cost of the flows, with and without the lag
    dilutions = {}
    for label, lags in (('NAV of the day before', LAGS), ('NAV of the day', None)):
        part, part_history = (strategy, history) if lags else run(data, lags)
        centralisations = part_history.centralisations()
        by_date = split_flows(part, centralisations).dilution()
        absolute = centralisations['flow'].iloc[1:].abs().sum()
        dilutions[label] = by_date
        out('{}: dilution {:.0f} EUR ({} centralisations with a gain for the shareholders in place, {} with a '
            'loss), implied swing factor {:.1f} bp'.format(label, by_date.sum(), int((by_date < 0).sum()),
                                                          int((by_date > 0).sum()), by_date.sum() / absolute * 1e4))

    # 4. one share: PnL minus fees, the change of its NAV
    fees = share_fees(history, 'A').sum()
    gap = nav.iloc[-1] - nav.iloc[0] - (investor.total['pnl_total'] - fees)
    out('one share: change of NAV {:.4f} EUR = PnL {:.4f} - fees {:.4f} (gap {:.1e}); performance fee of the fund '
        '{:.0f} EUR'.format(nav.iloc[-1] - nav.iloc[0], investor.total['pnl_total'], fees, gap,
                            states['performance_fee'].sum()))
    return dict(strategy=strategy, fund=fund, investor=investor, history=history, table=table, dilutions=dilutions,
                gap=gap)


if __name__ == '__main__':
    main()
