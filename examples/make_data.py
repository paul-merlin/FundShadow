"""Synthetic data of a European equity fund, for the walkthrough (examples/walkthrough.py).

Run: python examples/make_data.py [output folder]   (examples/data by default)

The fund is invented: six stocks listed in euros, pounds and Swiss francs, two years of daily prices, a dividend, a
split, a euro share class and a dollar share class with a performance fee. The manager trades on convictions and
also buys or sells a basket of the portfolio when investors subscribe or redeem, at a price slightly worse than the
close (spread) plus brokerage: these flow-driven trades are what the walkthrough identifies and prices.

Files written (CSV): prices (local currency), fx (euros per unit), currencies, benchmark (in euros), executions,
corporate and flows.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATES = pd.bdate_range('2022-01-03', '2023-12-29')
CURRENCIES = {'ALPHA': 'EUR', 'BETA': 'EUR', 'GAMMA': 'EUR', 'ZETA': 'EUR', 'DELTA': 'GBP', 'EPSILON': 'CHF'}
SPREAD, BROKERAGE = 0.0015, 0.0005


def market(rng):
    """Close prices (local currency), FX rates (euros per unit) and corporate actions."""
    n, assets = len(DATES), list(CURRENCIES)
    factor = rng.normal(0.0002, 0.010, n)
    returns = factor[:, None] * rng.uniform(0.7, 1.3, len(assets)) + rng.normal(0.0, 0.012, (n, len(assets)))
    prices = pd.DataFrame(40.0 * np.exp(np.cumsum(returns, axis=0)) * rng.uniform(0.5, 2.0, len(assets)),
                          index=DATES, columns=assets)
    fx = pd.DataFrame({'EUR': 1.0,
                       'GBP': 1.17 * np.exp(np.cumsum(rng.normal(0, 0.004, n))),
                       'CHF': 0.96 * np.exp(np.cumsum(rng.normal(0, 0.003, n))),
                       'USD': 0.90 * np.exp(np.cumsum(rng.normal(0, 0.005, n)))}, index=DATES)
    # a dividend of ALPHA every May and a two-for-one split of BETA
    events = []
    for date in (DATES[DATES.searchsorted(pd.Timestamp('2022-05-10'))],
                 DATES[DATES.searchsorted(pd.Timestamp('2023-05-10'))]):
        prices.loc[date:, 'ALPHA'] /= 1.03  # the close drops by the dividend, 3% of the close after it
        events.append({'date': date, 'asset': 'ALPHA', 'dividend': round(0.03 * prices.at[date, 'ALPHA'], 6)})
    split = DATES[DATES.searchsorted(pd.Timestamp('2022-11-15'))]
    prices.loc[split:, 'BETA'] /= 2.0
    events.append({'date': split, 'asset': 'BETA', 'shares': 2.0})
    return prices, fx, pd.DataFrame(events)


def simulate(seed=0):
    rng = np.random.default_rng(seed)
    prices, fx, corporate = market(rng)
    assets = list(CURRENCIES)
    eur = prices * np.array([fx[CURRENCIES[a]].to_numpy() for a in assets]).T  # value of one share in euros

    # flows: the euro class I is launched with 100,000 shares at 100, the dollar class R in 2022 at 100 dollars
    flow_dates = DATES[np.sort(rng.choice(np.arange(1, len(DATES)), 60, replace=False))]
    flows = pd.DataFrame({'timestamp': flow_dates, 'share_class': 'I',
                          'delta_shares': np.round(rng.normal(0, 1, 60) * 2500 + 300)})
    r_dates = DATES[np.sort(rng.choice(np.arange(120, len(DATES)), 15, replace=False))]
    r_flows = pd.DataFrame({'timestamp': r_dates, 'share_class': 'R',
                            'delta_shares': np.concatenate([[20000.0], np.round(rng.normal(0, 1, 14) * 2000)])})
    flows = pd.concat([pd.DataFrame({'timestamp': [DATES[0]], 'share_class': ['I'], 'delta_shares': [100000.0]}),
                       flows, r_flows], ignore_index=True).sort_values('timestamp', kind='stable')

    # executions: launch, conviction trades, and flow-driven baskets at the centralisation dates
    rows, position = [], dict.fromkeys(assets, 0.0)
    flow_by_date = flows.groupby('timestamp').apply(
        lambda f: (f['delta_shares'] * np.where(f['share_class'] == 'R', 100 * fx.at[f.name, 'USD'], 100.0)).sum(),
        include_groups=False)
    level = 1.0  # rough NAV level of the fund, to size the baskets
    for k, date in enumerate(DATES):
        closes, values = prices.loc[date], eur.loc[date]
        if k:
            level *= 1 + float(np.mean(eur.iloc[k] / eur.iloc[k - 1] - 1))
        if date in corporate.loc[corporate['asset'] == 'BETA', 'date'].values:
            position['BETA'] *= 2.0
        orders = {}
        if k == 0:
            orders = {a: 0.95 * 1e7 / len(assets) / values[a] for a in assets}
        elif date in flow_by_date.index:
            total = sum(position[a] * values[a] for a in assets)
            invested = 0.95 * flow_by_date[date] * level
            orders = {a: invested * position[a] / total for a in assets if position[a]}
        if k and rng.random() < 0.2:  # a conviction trade
            asset = rng.choice(assets)
            total = sum(position[a] * values[a] for a in assets)
            quantity = rng.normal(0, 0.02) * total / values[asset]
            orders[asset] = orders.get(asset, 0.0) + max(quantity, -position[asset])
        for asset, quantity in orders.items():
            quantity = float(np.round(quantity))
            if quantity == 0:
                continue
            gross = closes[asset] * (1 + np.sign(quantity) * SPREAD * rng.uniform(0.5, 1.5))
            local = CURRENCIES[asset] != 'EUR' and rng.random() < 0.7
            rows.append({'timestamp': date, 'asset': asset,
                         'quantity': quantity, 'price': round(gross, 4),
                         'costs': round(abs(quantity) * gross * BROKERAGE, 2),
                         'settlement_currency': CURRENCIES[asset] if local else 'EUR',
                         'fx': 1.0 if local or CURRENCIES[asset] == 'EUR' else fx.at[date, CURRENCIES[asset]]})
            position[asset] += quantity
    executions = pd.DataFrame(rows)
    benchmark = (eur / eur.iloc[0]).mean(axis=1).rename('level')
    currencies = pd.DataFrame({'asset': list(CURRENCIES), 'currency': list(CURRENCIES.values())})
    return dict(prices=prices, fx=fx, currencies=currencies, benchmark=benchmark, executions=executions,
                corporate=corporate, flows=flows)


def main(folder=None):
    folder = Path(folder) if folder else Path(__file__).resolve().parent / 'data'
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in simulate().items():
        frame.to_csv(folder / '{}.csv'.format(name), index=name in ('prices', 'fx', 'benchmark'),
                     index_label='date', float_format='%.10g')
    return folder


if __name__ == '__main__':
    print('Data written to', main(sys.argv[1] if len(sys.argv) > 1 else None))
