"""A bond fund with a Bund future and a dollar class hedged by FX forwards, on invented data.

Run: python examples/bond_fund.py

The fund is invented. It is valued daily in euros over 2023-2024 and holds four bonds: two government bonds, a
short one that is redeemed in September 2024, and a corporate FRN on Euribor 3 months. It sells Bund futures to
reduce its duration; the futures are executed by one broker and given up to the clearing broker, which holds the
margin account. It has two share classes: I in euros, and H in dollars, hedged every month by one-month forwards.

1. the investment strategy: bonds at their dirty price, coupons and redemption as events, futures funded by the
   cash of the fund, their margins moved to the margin account the next business day;
2. its attribution by category of asset;
3. the two classes, the hedge ratio of the hedged class, the exposure to the clearing broker;
4. the cost of the flows: the dilution and the implied swing factor;
5. one share of the hedged class: its fraction of the fund and of the hedge of its class explain the change of its
   NAV exactly.
"""
import numpy as np
import pandas as pd

from fundshadow import COMPONENTS, ShareClass, aggregate, decompose, run_fund, split_flows
from fundshadow.bonds import FixedRateBond, FloatingRateBond, prepare_bonds
from fundshadow.cash import CashAccount, account_prices, exposures, transfer_executions
from fundshadow.forwards import discount_factors, hedge_ratio, prepare_forwards
from fundshadow.futures import Future, prepare_futures
from fundshadow.portfolio import build_strategy
from fundshadow.share import overlay_fraction, share_fees, share_fraction, transpose

DATES = pd.bdate_range('2023-01-02', '2024-12-31')
# Euribor 3 months, from before the start of the coupon period of the FRN that is current at the start
_DAYS = pd.bdate_range('2022-06-01', DATES[-1])
EURIBOR = pd.Series(0.025 + 0.012 * np.sin(np.linspace(-0.6, 2.5, len(_DAYS))), index=_DAYS)
RATES = {'EUR': EURIBOR[DATES] - 0.001, 'USD': EURIBOR[DATES] + 0.015}  # ESTR and SOFR, roughly
BONDS = [FixedRateBond('OAT-2028', '2018-05-25', '2028-05-25', 0.0075),
         FixedRateBond('BTP-2027', '2022-02-01', '2027-02-01', 0.02),
         FixedRateBond('SCHATZ-2024', '2022-09-13', '2024-09-13', 0.004),
         FloatingRateBond('CORP-FRN', '2022-06-15', '2027-06-15', 0.008, EURIBOR)]
SPREADS = {'OAT-2028': 0.0035, 'BTP-2027': 0.012, 'SCHATZ-2024': -0.002}  # yield spreads over the Bund
HALF_SPREAD = {'OAT-2028': 0.10, 'BTP-2027': 0.12, 'SCHATZ-2024': 0.05, 'CORP-FRN': 0.25}  # points of price
FUTURE = Future('FGBL', 'EUR', 1000.0, initial_margin=4000.0)
MARGIN = CashAccount('MARGIN', 'EUR', 'CLEARER', kind='margin', rates=RATES['EUR'], spread=-0.001)
GROUPS = {'OAT-2028': 'Government bonds', 'BTP-2027': 'Government bonds', 'SCHATZ-2024': 'Government bonds',
          'CORP-FRN': 'Corporate FRN', 'FGBL': 'Bund future', 'MARGIN': 'Margin account'}


def market(rng):
    """Clean prices of the bonds, quotes of the future, exchange rates."""
    n = len(DATES)
    bund = 0.025 + np.cumsum(rng.normal(0.0, 0.0004, n))
    clean = {}
    for bond in BONDS[:3]:
        # at par from two days before the maturity, when a trade would settle after it
        last = DATES[DATES.searchsorted(bond.maturity) - 2]
        clean[bond.asset] = [bond.clean_price(bund[k] + SPREADS[bond.asset], day) if day < last else 100.0
                             for k, day in enumerate(DATES)]
    clean['CORP-FRN'] = 100.0 + 0.3 * np.cumsum(rng.normal(0.0, 0.03, n)) / np.sqrt(n) * 10
    prices = pd.DataFrame(clean, index=DATES)
    quotes = pd.DataFrame({'FGBL': 135.0 * np.exp(-8.5 * (bund - bund[0]))}, index=DATES)
    fx = pd.DataFrame({'EUR': 1.0, 'USD': 0.92 * np.exp(np.cumsum(rng.normal(0.0, 0.005, n)))}, index=DATES)
    return prices, quotes, fx


def simulate(seed=1):
    rng = np.random.default_rng(seed)
    prices, quotes, fx = market(rng)

    # flows: class I launched with 200,000 shares at 100 euros, class H with 50,000 shares at 100 dollars
    dates_i = DATES[np.sort(rng.choice(np.arange(1, len(DATES)), 40, replace=False))]
    dates_h = DATES[np.sort(rng.choice(np.arange(1, len(DATES)), 12, replace=False))]
    flows = pd.concat([
        pd.DataFrame({'timestamp': [DATES[0]] * 2, 'share_class': ['I', 'H'], 'delta_shares': [200000.0, 50000.0]}),
        pd.DataFrame({'timestamp': dates_i, 'share_class': 'I', 'delta_shares': np.round(rng.normal(0, 5000, 40))}),
        pd.DataFrame({'timestamp': dates_h, 'share_class': 'H', 'delta_shares': np.round(rng.normal(0, 2000, 12))}),
    ], ignore_index=True).sort_values('timestamp', kind='stable')
    flows = flows[flows['delta_shares'] != 0]
    usd_price = np.where(flows['share_class'] == 'H', 100.0 * fx['USD'].reindex(flows['timestamp']).to_numpy(), 100.0)
    net_flow = (flows['delta_shares'] * usd_price).groupby(flows['timestamp']).sum()  # euros, roughly

    # bonds: bought at the launch, then baskets on the flows; the SCHATZ redeemed is reinvested in the BTP
    weights = {'OAT-2028': 0.35, 'BTP-2027': 0.25, 'SCHATZ-2024': 0.2, 'CORP-FRN': 0.2}
    rows, nominal = [], dict.fromkeys(weights, 0.0)
    redemption = pd.Timestamp('2024-09-13')
    for date in DATES:
        orders = {}
        if date == DATES[0]:
            orders = {a: 0.97 * net_flow[date] * w / (prices.at[date, a] / 100) for a, w in weights.items()}
        elif date in net_flow.index:
            held = {a: nominal[a] * prices.at[date, a] / 100 for a in nominal if nominal[a]}
            total = sum(held.values())
            orders = {a: 0.97 * net_flow[date] * value / total / (prices.at[date, a] / 100)
                      for a, value in held.items()}
        if date == DATES[DATES.searchsorted(redemption)]:
            nominal['SCHATZ-2024'] = 0.0
            orders['BTP-2027'] = orders.get('BTP-2027', 0.0) + 0.2 * 2.4e7 / (prices.at[date, 'BTP-2027'] / 100)
        for asset, quantity in orders.items():
            quantity = float(np.round(quantity, -3))
            if quantity == 0:
                continue
            price = prices.at[date, asset] + np.sign(quantity) * HALF_SPREAD[asset] * rng.uniform(0.5, 1.5)
            rows.append({'timestamp': date, 'asset': asset, 'quantity': quantity, 'price': round(price, 3),
                         'costs': 0.0})
            nominal[asset] += quantity
    bonds = pd.DataFrame(rows)

    # Bund futures: sold to cut about a quarter of the duration, resized at the start of each month
    months = DATES[DATES.to_series().dt.to_period('M').diff().ne(pd.Timedelta(0)).to_numpy()]
    rows, contracts, value = [], 0.0, 0.0
    for date in DATES:
        value += net_flow.get(date, 0.0)
        if date in months:
            target = -np.round(0.25 * value / (quotes.at[date, 'FGBL'] * 1000))
            if target != contracts:
                rows.append({'timestamp': date, 'asset': 'FGBL', 'quantity': target - contracts,
                             'price': round(quotes.at[date, 'FGBL'] - np.sign(target - contracts) * 0.01, 2),
                             'costs': 2.0 * abs(target - contracts), 'broker': 'EXECUTING'})
                contracts = target
    futures = pd.DataFrame(rows)
    return dict(prices=prices, quotes=quotes, fx=fx, flows=flows, bonds=bonds, futures=futures, months=months)


def investment_strategy(data):
    """Bonds, futures and the margin account, in one strategy."""
    dates, fx = DATES, data['fx']
    bonds, prices, corporate = prepare_bonds(BONDS, data['bonds'], data['prices'], dates)
    futures, quotes, transfers = prepare_futures([FUTURE], data['futures'], data['quotes'], dates, [MARGIN],
                                                 give_up={'EXECUTING': 'CLEARER'})
    prices = prices.join(quotes).join(account_prices([MARGIN], dates))
    executions = pd.concat([bonds, futures, transfer_executions([MARGIN], transfers, prices)], ignore_index=True)
    currencies = {asset: 'EUR' for asset in GROUPS}
    return build_strategy(executions, prices, fx, currencies, 'EUR', dates, corporate), transfers


def hedge(data, history):
    """One-month forwards buying the dollars that class H is worth, rolled at the start of each month."""
    fx, months = data['fx'], data['months']
    value = history.share_class('H')['value']
    rows = []
    for k, date in enumerate(months):
        maturity = months[k + 1] if k + 1 < len(months) else date + pd.offsets.BMonthBegin()
        df = {c: discount_factors(RATES[c], maturity, [date]).iloc[0] for c in RATES}
        rate = fx.at[date, 'USD'] * df['USD'] / df['EUR']  # forward rate, euros per dollar
        euros = value.at[date]
        rows.append({'timestamp': date, 'buy_currency': 'USD', 'buy_amount': euros / rate, 'sell_currency': 'EUR',
                     'sell_amount': euros, 'maturity': maturity})
    trades, legs, currencies = prepare_forwards(pd.DataFrame(rows), DATES, fx, 'EUR', RATES)
    return build_strategy(trades, legs, fx, currencies, 'EUR', DATES)


def main(verbose=True, seed=1):
    def out(*args):
        if verbose:
            print(*args)

    data = simulate(seed)
    fx = data['fx']

    # 1-2. the strategy and its attribution by category
    strategy, transfers = investment_strategy(data)
    fund = decompose(strategy.trades, strategy.closes, strategy.ratios)
    by_group = aggregate(fund, GROUPS)[COMPONENTS]
    out('\n== Investment strategy by category (EUR)\n' + by_group.round(0).to_string())

    # 3. the classes: the hedge is sized on the value of class H, then borne by class H only
    classes = [ShareClass('I', 'EUR', fee=0.004), ShareClass('H', 'USD', fee=0.006)]
    unhedged = run_fund(strategy, data['flows'], classes, fx, 'EUR')
    overlay = hedge(data, unhedged)
    history = run_fund(strategy, data['flows'], classes, fx, 'EUR', overlays={'H': overlay})
    for name in ('I', 'H'):
        nav = history.share_class(name)['nav'].dropna()
        out('class {}: NAV {:.2f} -> {:.2f}'.format(name, nav.iloc[0], nav.iloc[-1]))
    nav_unhedged = unhedged.share_class('H')['nav'].dropna()
    out('class H without its hedge would have ended at {:.2f} dollars'.format(nav_unhedged.iloc[-1]))
    ratio = hedge_ratio(history, 'H', overlay)
    out('hedge ratio of class H: {:.1%} to {:.1%}'.format(ratio.min(), ratio.max()))
    exposure = exposures(strategy, [MARGIN], aum=history.fund['aum'], pending=transfers)
    out('cash at risk with the clearing broker: up to {:.2%} of the net assets'.format(
        exposure[('ratio', 'CLEARER')].max()))

    # 4. the cost of the flows
    centralisations = history.centralisations()
    split = split_flows(strategy, centralisations)
    dilution = split.dilution().sum()
    absolute = centralisations['flow'].iloc[1:].abs().sum()
    out('dilution {:.0f} EUR on {:.1f} m EUR of net flows: implied swing factor {:.1f} bp'.format(
        dilution, absolute / 1e6, dilution / absolute * 1e4))

    # 5. one share of class H: its fraction of the fund, and 1 / N of the hedge of its class
    pnl = 0.0
    for part, fraction in ((strategy, share_fraction(history, 'H')), (overlay, overlay_fraction(history, 'H'))):
        share = transpose(part, fraction)
        pnl += decompose(share.trades, share.closes, share.ratios).total['pnl_total']
    states = history.share_class('H')
    nav = states['value'] / states['shares']  # euros
    fees = share_fees(history, 'H').sum()
    gap = nav.iloc[-1] - nav.iloc[0] - (pnl - fees)
    out('one share of H: change of NAV {:.4f} EUR = PnL {:.4f} - fees {:.4f} (gap {:.1e})'.format(
        nav.iloc[-1] - nav.iloc[0], pnl, fees, gap))
    return dict(strategy=strategy, fund=fund, by_group=by_group, history=history, ratio=ratio, exposure=exposure,
                dilution=dilution, gap=gap)


if __name__ == '__main__':
    main()
