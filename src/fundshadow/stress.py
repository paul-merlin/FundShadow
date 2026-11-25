"""Stress scenarios: a shock on the prices, the orders it triggers, the redemptions it brings, and the cash to pay them.

A :class:`Scenario` shocks the prices (by asset, by asset class, or one shock for the rest), the exchange rates and
the volumes, and asks the fund for redemptions. :func:`run_stress` applies it to the fund at a date
(:class:`FundState`) and follows its effects, each with the module that measures it:

* the **PnL** of the positions, with the open orders the shock triggers (:func:`fundshadow.orders.stress_with_orders`;
  only the orders resting in the order book of the exchange are executed, the others are reported);
* the **NAV** after the shock, and the **redemptions**: a fraction of it, paid ``flow_cycle`` business days later;
* the **cash** to pay them, date by date: the cash of the fund and of the stop-losses executed, the variation margin
  of the derivatives (their PnL, paid or received the next business day), the currency balances (the next business
  day), the sale of the listed assets at a share of their stressed volume (:mod:`fundshadow.liquidity`), the
  redemption of the target funds at their terms, with a run of their other investors or their terms changed (a gate,
  a suspension: :mod:`fundshadow.target_funds`), and the end of the financing contracts (:mod:`fundshadow.financing`);
* the **coverage** of the redemptions: the cash available at their payment date over the amount, the shortfall, the
  first date the cash covers them, and the largest redemption the fund can pay at that date;
* the **leverage** after the shock (:mod:`fundshadow.leverage`), when the exposures before it are given.

:func:`historical_shocks` builds the shocks of a past period (March 2020, the gilt crisis of 2022...) from the prices;
:func:`run_stress` with several scenarios gives one row per scenario.
"""
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from fundshadow.financing import financing_ladder
from fundshadow.leverage import BASE_CASH, DERIVATIVES, leverage
from fundshadow.liquidity import liquidation_schedule
from fundshadow.orders import stress_with_orders
from fundshadow.target_funds import redemption_ladder


@dataclass
class Scenario:
    """A stress scenario.

    :param shocks: relative change of the local price by asset
    :param classes: relative change by asset class, for the assets without their own shock
    :param default: relative change of the other assets (not of the cash, the currencies and the financing contracts)
    :param fx: relative change of the value of a currency in the fund currency
    :param gap: True when the prices jump (the stops execute at the shocked price), False when they move gradually
    :param volume: factor on the average daily volumes
    :param costs: cost of a sale as a fraction of its value
    :param redemption: fraction of the NAV after the shock redeemed
    :param others: fraction of each target fund redeemed by its other investors at each NAV date
    :param terms: changes of the terms of the target funds, by asset: ``{'F': {'gate': 0.1}}``
    :param method: ``'fastest'`` or ``'pro_rata'`` (:func:`fundshadow.liquidity.liquidation_schedule`)
    """
    name: str
    shocks: dict = field(default_factory=dict)
    classes: dict = field(default_factory=dict)
    default: float = 0.0
    fx: dict = field(default_factory=dict)
    gap: bool = True
    volume: float = 1.0
    costs: float = 0.0
    redemption: float = 0.0
    others: float = 0.0
    terms: dict = field(default_factory=dict)
    method: str = 'fastest'


@dataclass
class FundState:
    """The fund at the date of the stress.

    :param nav: net assets; ``cash`` the cash in the fund currency actually held (NAV less the market values, the row
        ``BASE_CASH`` of :func:`fundshadow.leverage.exposures`)
    :param positions: quantity by asset, the derivatives included; ``prices`` their local prices
    :param fx: value of each currency in the fund currency (Series, 1 for the fund currency); ``currencies`` the local
        currency by asset (the fund currency by default)
    :param kinds: kind of each asset as in :mod:`fundshadow.leverage` (``'security'`` by default): the derivatives
        pay their PnL as margin, the ``'currency'`` balances are cash, the ``'cash'`` accounts and financing contracts
        are not sold
    :param asset_classes: asset class by asset, for the shocks by class
    :param adv: average daily volume by asset; ``participation`` the share of it the fund takes
    :param orders: open orders (:func:`fundshadow.orders.open_orders`), in local prices
    :param target_terms: :class:`fundshadow.target_funds.FundTerms` by target fund; ``fund_shares`` and
        ``subscribed`` as for :func:`fundshadow.target_funds.redemption_ladder`
    :param contracts: financing contracts (:mod:`fundshadow.financing`)
    :param exposures: table of :func:`fundshadow.leverage.exposures` at the date, for the leverage after the shock
    :param flow_cycle: business days between a redemption and its payment
    """
    date: object
    nav: float
    cash: float
    positions: pd.Series
    prices: pd.Series
    fx: pd.Series = None
    currencies: dict = None
    fund_currency: str = 'EUR'
    kinds: dict = None
    asset_classes: dict = None
    adv: pd.Series = None
    participation: float = 0.2
    orders: pd.DataFrame = None
    trusted: tuple = ('exchange',)
    target_terms: dict = None
    fund_shares: dict = None
    subscribed: dict = None
    contracts: list = None
    exposures: pd.DataFrame = None
    flow_cycle: int = 3
    holidays: tuple = ()


@dataclass
class StressResult:
    """Result of a scenario: ``summary`` (Series), ``pnl`` by asset, ``fills`` of the orders, ``cash`` the cash
    available by date and source, ``coverage`` the cumulative cash against the redemptions by date."""
    summary: pd.Series
    pnl: pd.DataFrame
    fills: pd.Series
    cash: pd.DataFrame
    coverage: pd.DataFrame


def historical_shocks(prices, start, end):
    """Relative change of each price from ``start`` to ``end``: the shocks of a past period."""
    prices = prices.sort_index().ffill()
    before = prices.loc[:pd.Timestamp(start)].iloc[-1]
    after = prices.loc[:pd.Timestamp(end)].iloc[-1]
    return (after / before - 1.0).dropna()


def _shocks(scenario, state, assets, kinds):
    """Shock of the local price of each asset."""
    classes = state.asset_classes or {}
    shocks = {}
    for asset in assets:
        if asset in scenario.shocks:
            shocks[asset] = scenario.shocks[asset]
        elif classes.get(asset) in scenario.classes:
            shocks[asset] = scenario.classes[classes[asset]]
        elif kinds.get(asset, 'security') in ('cash', 'currency'):
            shocks[asset] = 0.0
        else:
            shocks[asset] = scenario.default
    return pd.Series(shocks, dtype=float)


def _business_day(date, days, holidays):
    closed = np.array(list(holidays), dtype='datetime64[D]')
    return pd.Timestamp(np.busday_offset(np.datetime64(pd.Timestamp(date).date(), 'D'), days, roll='forward',
                                         holidays=closed))


def _one(scenario, state):
    date = pd.Timestamp(state.date)
    kinds = dict(state.kinds or {})
    currencies = state.currencies or {}
    contracts = state.contracts or []
    for contract in contracts:
        kinds.setdefault(contract.name, 'cash')
    positions = state.positions[state.positions != 0].astype(float)
    assets = positions.index.union(state.orders['asset'].unique() if state.orders is not None else [])
    prices = state.prices.reindex(assets).astype(float)
    fx = state.fx if state.fx is not None else pd.Series({state.fund_currency: 1.0})
    currency = pd.Series({asset: (asset if kinds.get(asset) == 'currency' else currencies.get(asset,
                                                                                               state.fund_currency))
                          for asset in assets})
    rate = currency.map(fx).astype(float)
    if rate.isna().any():
        raise ValueError('No exchange rate for {}'.format(sorted(set(currency[rate.isna()]))))
    rate_after = rate * (1.0 + currency.map(lambda c: scenario.fx.get(c, 0.0)))
    shocks = _shocks(scenario, state, assets, kinds)

    # PnL with the orders, in the local currency, then in the fund currency
    no_orders = pd.DataFrame(columns=['asset', 'remaining', 'type', 'held_by'])
    orders = state.orders if state.orders is not None else no_orders
    table, fills = stress_with_orders(positions, prices, shocks, orders, gap=scenario.gap, trusted=state.trusted)
    held = table['position']
    holding = held * (table['shocked'] * rate_after - table['price'] * rate)
    order_effect = (table['pnl_orders'] - table['pnl']) * rate_after
    pnl = pd.DataFrame({'position': held, 'executed': table['executed'], 'untrusted': table['untrusted'],
                        'price': table['price'], 'shocked': table['shocked'], 'pnl': holding,
                        'pnl_orders': holding + order_effect})
    nav_after = state.nav + pnl['pnl_orders'].sum()

    # cash of the orders executed on securities: sold at their fill, the rest of the position at the shocked price
    derivative = pd.Series({asset: kinds.get(asset, 'security') in DERIVATIVES for asset in assets})
    done = orders[fills.notna() & orders['held_by'].isin(state.trusted)] if len(orders) else orders
    order_cash = 0.0
    for index, order in done.iterrows():
        if not derivative[order['asset']]:
            order_cash -= order['remaining'] * fills[index] * rate_after[order['asset']]
    after = held + pnl["executed"]

    # cash available, by date and source
    tomorrow = _business_day(date, 1, state.holidays)
    sources = {'cash': pd.Series({date: state.cash + order_cash})}
    margin = pnl.loc[derivative[pnl.index], 'pnl_orders'].sum()
    if margin:
        sources['margin'] = pd.Series({tomorrow: margin})
    currency_cash = sum(after[a] * prices[a] * rate_after[a] for a in assets if kinds.get(a) == 'currency')
    if currency_cash:
        sources['currencies'] = pd.Series({tomorrow: currency_cash})
    shocked_fund = table['shocked'] * rate_after
    terms = dict(state.target_terms or {})
    for asset, changes in scenario.terms.items():
        terms[asset] = replace(terms[asset], **changes)
    listed = [a for a in assets if kinds.get(a, 'security') == 'security' and a not in terms and after[a] != 0]
    if listed and state.adv is not None:
        schedule = liquidation_schedule(after[listed], shocked_fund[listed], state.adv, date,
                                        participation=state.participation, stress=scenario.volume,
                                        method=scenario.method, costs=scenario.costs, holidays=state.holidays)
        sources['listed'] = schedule.sum(axis=1)
    if terms:
        ladder = redemption_ladder(after, shocked_fund, terms, date, state.fund_shares, scenario.others,
                                   state.subscribed)
        if not ladder.empty:
            sources['target funds'] = ladder.sum(axis=1)
    if contracts:
        due = financing_ladder(contracts, date, state.fund_currency, None if state.fx is None else
                               pd.DataFrame([fx], index=[date]), state.holidays)
        if not due.empty:
            sources['financing'] = due.sum(axis=1)
    cash = pd.DataFrame(sources).fillna(0.0)
    cash = cash.groupby(level=0, dropna=False).sum().sort_index(na_position='last')
    cash.index.name = 'date'

    # coverage of the redemptions at their payment date
    redeemed = scenario.redemption * nav_after
    payment = _business_day(date, state.flow_cycle, state.holidays)
    dated = cash[cash.index.notna()].sum(axis=1).cumsum()
    coverage = pd.DataFrame({'available': dated, 'redemptions': redeemed})
    available = dated[dated.index <= payment].iloc[-1] if (dated.index <= payment).any() else 0.0
    covered = dated[dated >= redeemed - 1e-9]
    unsold = [a for a in assets if kinds.get(a, 'security') == 'security' and a not in terms and a not in listed
              and after[a] != 0]
    summary = {
        'pnl': pnl['pnl_orders'].sum(), 'pnl_without_orders': pnl['pnl'].sum(), 'nav_after': nav_after,
        'return': nav_after / state.nav - 1.0,
        'untrusted_orders': float((pnl['untrusted'].abs() * pnl['price'] * rate).sum()),
        'redemption': redeemed, 'payment_date': payment, 'available': available,
        'coverage': available / redeemed if redeemed else np.inf,
        'shortfall': max(redeemed - available, 0.0),
        'covered_on': covered.index[0] if len(covered) else pd.NaT,
        'redeemable': available / nav_after if nav_after else np.nan,
        'without_volume': float(sum(after[a] * shocked_fund[a] for a in unsold)),
    }

    # leverage after the shock: each exposure moves with its own price, or the price of its underlying
    if state.exposures is not None:
        stressed = state.exposures.copy()
        for asset in stressed.index:
            if stressed.at[asset, 'kind'] == 'cash' or asset == BASE_CASH:
                continue
            key = asset if asset in shocks.index else stressed.at[asset, 'underlying']
            if key not in shocks.index:
                continue
            factor = (table.at[key, 'shocked'] * rate_after[key]) / (table.at[key, 'price'] * rate[key])
            if asset in held.index and held[asset]:
                factor *= after[asset] / held[asset]
            stressed.at[asset, 'exposure'] *= factor
        if BASE_CASH in stressed.index:
            stressed.at[BASE_CASH, 'exposure'] = state.cash + order_cash
        result = leverage(stressed, nav_after)
        summary.update({'gross': result['gross'], 'commitment': result['commitment'], 'ucits': result['ucits']})
    return StressResult(pd.Series(summary, name=scenario.name), pnl, fills, cash, coverage)


def run_stress(state, scenarios):
    """Apply one scenario, or several.

    :return: a :class:`StressResult` for one scenario; for a list, ``(summary, results)``: a DataFrame with one row
        per scenario and the results by name
    """
    if isinstance(scenarios, Scenario):
        return _one(scenarios, state)
    results = {scenario.name: _one(scenario, state) for scenario in scenarios}
    return pd.DataFrame({name: result.summary for name, result in results.items()}).T, results
