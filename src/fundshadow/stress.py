"""Stress scenarios: a shock on the prices, the orders it triggers, the redemptions it brings, and the cash to pay them.

A :class:`Scenario` shocks the prices (by asset, by asset class, or one shock for the rest), the exchange rates and
the volumes, and asks the fund for redemptions. :func:`run_stress` applies it to the fund at a date
(:class:`FundState`) and follows its effects, each with the module that measures it:

* the **PnL** of the positions, with the open orders the shock triggers (:func:`fundshadow.orders.stress_with_orders`;
  only the orders resting in the order book of the exchange are executed, the others are reported);
* the **NAV** after the shock, and the **redemptions**: a fraction of it, paid ``flow_cycle`` business days later;
* the **cash** to pay them, date by date: the cash of the fund and of the stop-losses executed, the currency
  balances (the next business day), the sale of the listed assets at a share of their stressed volume (:mod:`fundshadow.liquidity`), the
  redemption of the target funds at their terms, with a run of their other investors or their terms changed (a gate,
  a suspension: :mod:`fundshadow.target_funds`), and the end of the financing contracts (:mod:`fundshadow.financing`);
* the **calls** the shock brings, the next business day unless said otherwise: the variation margin of the
  futures (their PnL) and the rise of their initial margins, the excess of the margin accounts paying first; the
  collateral of the OTC derivatives (swaps, CDS, forwards) under the collateral agreement of each counterparty
  (:class:`CollateralAgreement`: threshold, minimum transfer, lag), on the change of their value; the margin calls
  of the repos and of the cash collateral of securities lending, when the securities given or lent fall or the
  haircut rises. The options bought pay nothing until they are sold;
* the **tools of the fund** (:class:`FundTools`): swing pricing (the redeeming investors paid at a NAV lowered by
  the swing factor when the redemptions exceed the threshold, the difference staying in the fund), redemptions in
  kind (a share of the redemptions paid with a slice of the securities and target funds, pro rata), and a gate (at
  most a fraction of the NAV paid per dealing date, the rest carried to the next business days);
* the **coverage** of the redemptions: at each payment date, the cash available over the cash paid so far, the
  shortfall, the first date the cash covers them, and the largest redemption the fund can pay at the first date;
* the **leverage** after the shock (:mod:`fundshadow.leverage`), when the exposures before it are given.

:func:`historical_shocks` builds the shocks of a past period (March 2020, the gilt crisis of 2022...) from the prices;
:func:`run_stress` with several scenarios gives one row per scenario.
"""
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from fundshadow.financing import _cash, financing_ladder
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
    :param tools: changes of the tools of the fund in the scenario: ``{'gate': 0.1}``
    :param initial_margin: factor on the initial margins of the futures (1.5 for a rise of 50%)
    :param haircut: rise of the haircut of the repos and securities lending, a fraction of the value of the
        securities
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
    tools: dict = field(default_factory=dict)
    initial_margin: float = 1.0
    haircut: float = 0.0


@dataclass
class CollateralAgreement:
    """Collateral agreement (CSA) with a counterparty on OTC derivatives: the collateral moves when the value of the
    derivatives beyond the ``threshold`` changes by ``minimum_transfer`` at least, ``lag`` business days later."""
    threshold: float = 0.0
    minimum_transfer: float = 0.0
    lag: int = 1


@dataclass
class FundTools:
    """Liquidity management tools of the fund itself.

    :param swing_factor: fraction the NAV paid to the redeeming investors is lowered by, when the redemptions exceed
        ``swing_threshold`` (a fraction of the NAV)
    :param in_kind: fraction of the redemptions paid in kind, with a slice of the securities and target funds
    :param gate: fraction of the NAV paid at most per dealing date (every business day), None without gate
    """
    swing_factor: float = 0.0
    swing_threshold: float = 0.0
    in_kind: float = 0.0
    gate: float = None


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
    :param tools: :class:`FundTools` of the fund
    :param initial_margins: initial margin per contract of each future, in the fund currency; ``margin_excess`` the
        cash in the margin accounts above the initial margins
    :param counterparties: counterparty of each OTC derivative; ``agreements`` the :class:`CollateralAgreement` by
        counterparty (none: no collateral moves); ``otc_values`` the value of each OTC derivative before the shock
        (0 by default)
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
    tools: FundTools = None
    initial_margins: pd.Series = None
    margin_excess: float = 0.0
    counterparties: dict = None
    agreements: dict = None
    otc_values: pd.Series = None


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


def _calls(scenario, state, pnl, kinds, after, shocked_fund, date):
    """Margin, collateral and haircut calls (negative: paid by the fund), by date."""
    tomorrow = _business_day(date, 1, state.holidays)
    calls = {}
    futures = [a for a in pnl.index if kinds.get(a) == 'future']
    if futures:
        variation = pnl.loc[futures, 'pnl_orders'].sum()
        margins = state.initial_margins if state.initial_margins is not None else pd.Series(dtype=float)
        rise = sum(abs(after[a]) * margins.get(a, 0.0) for a in futures) * (scenario.initial_margin - 1.0)
        flow = variation - rise
        if flow < 0:  # the excess of the margin accounts pays first
            flow = min(flow + state.margin_excess, 0.0)
        calls['margin'] = pd.Series({tomorrow: flow}) if flow else pd.Series(dtype=float)
    otc = [a for a in pnl.index if kinds.get(a) in ('swap', 'cds_sold', 'cds_bought', 'forward_leg', 'derivative')]
    flows = {}
    for counterparty in sorted({(state.counterparties or {}).get(a) for a in otc} - {None}):
        agreement = (state.agreements or {}).get(counterparty)
        if agreement is None:
            continue
        assets = [a for a in otc if state.counterparties.get(a) == counterparty]
        values = state.otc_values if state.otc_values is not None else pd.Series(dtype=float)
        before = float(sum(values.get(a, 0.0) for a in assets))
        moved = before + float(pnl.loc[assets, 'pnl_orders'].sum())

        def held(value):  # collateral held by the fund (positive) or posted (negative)
            return np.sign(value) * max(abs(value) - agreement.threshold, 0.0)
        flow = held(moved) - held(before)
        if abs(flow) >= max(agreement.minimum_transfer, 1e-12):
            day = _business_day(date, agreement.lag, state.holidays)
            flows[day] = flows.get(day, 0.0) + flow
    calls['collateral'] = pd.Series(flows, dtype=float)
    haircuts = {}
    for contract in state.contracts or []:
        if contract.kind == 'reverse_repo' or not contract.live(date) or not contract.cash or not contract.security:
            continue
        if contract.security not in shocked_fund.index:
            raise ValueError('No price of {}, given in the contract {}'.format(contract.security, contract.name))
        price = state.prices[contract.security] * _fx_rate(state, contract.security)
        before = contract.quantity * price
        moved = contract.quantity * shocked_fund[contract.security]
        debt = _cash(contract, date)
        allowed = moved * (debt / before - scenario.haircut)
        if debt > allowed:
            haircuts[tomorrow] = haircuts.get(tomorrow, 0.0) - (debt - allowed)
    calls['haircuts'] = pd.Series(haircuts, dtype=float)
    return calls


def _fx_rate(state, asset):
    currency = (state.currencies or {}).get(asset, state.fund_currency)
    return 1.0 if state.fx is None else float(state.fx[currency])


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
    shocked_fund = table['shocked'] * rate_after
    terms = dict(state.target_terms or {})
    for asset, changes in scenario.terms.items():
        terms[asset] = replace(terms[asset], **changes)

    # the redemptions, with the tools of the fund: swing pricing, in kind, gate
    tools = replace(state.tools or FundTools(), **scenario.tools)
    redeemed = scenario.redemption * nav_after
    swing = tools.swing_factor if scenario.redemption > tools.swing_threshold else 0.0
    paid = redeemed * (1.0 - swing)
    in_kind = tools.in_kind * paid
    sellable = [a for a in assets if kinds.get(a, 'security') == 'security' and after[a] > 0]
    value = float(sum(after[a] * shocked_fund[a] for a in sellable))
    slice_ = min(in_kind / value, 1.0) if value > 0 else 0.0
    after = after.copy()
    after[sellable] = after[sellable] * (1.0 - slice_)
    due = paid - in_kind
    per_date = tools.gate * nav_after * (1.0 - swing) * (1.0 - tools.in_kind) if tools.gate else due
    installments, k, left = {}, 0, due
    while left > 1e-9 and k < 1000:
        amount = min(left, per_date)
        installments[_business_day(date, k + state.flow_cycle, state.holidays)] = amount
        left -= amount
        k += 1
    if not installments:
        installments[_business_day(date, state.flow_cycle, state.holidays)] = 0.0
    redemptions = pd.Series(installments)

    # cash available, by date and source
    tomorrow = _business_day(date, 1, state.holidays)
    sources = {'cash': pd.Series({date: state.cash + order_cash})}
    calls = _calls(scenario, state, pnl, kinds, after, shocked_fund, date)
    for name, flows in calls.items():
        if len(flows):
            sources[name] = flows
    currency_cash = sum(after[a] * prices[a] * rate_after[a] for a in assets if kinds.get(a) == 'currency')
    if currency_cash:
        sources['currencies'] = pd.Series({tomorrow: currency_cash})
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
        repayments = financing_ladder(contracts, date, state.fund_currency, None if state.fx is None else
                                      pd.DataFrame([fx], index=[date]), state.holidays)
        if not repayments.empty:
            sources['financing'] = repayments.sum(axis=1)
    cash = pd.DataFrame(sources).fillna(0.0)
    cash = cash.groupby(level=0, dropna=False).sum().sort_index(na_position='last')
    cash.index.name = 'date'

    # coverage of the redemptions at each payment date
    dated = cash[cash.index.notna()].sum(axis=1)
    days = dated.index.union(redemptions.index)
    coverage = pd.DataFrame({'available': dated.reindex(days, fill_value=0.0).cumsum(),
                             'redemptions': redemptions.reindex(days, fill_value=0.0).cumsum()})
    at_payments = coverage.loc[redemptions.index]
    gap = at_payments['redemptions'] - at_payments['available']
    ratio = at_payments['available'] / at_payments['redemptions'].where(at_payments['redemptions'] > 0)
    payment, last = redemptions.index[0], redemptions.index[-1]
    covered = coverage['available'][coverage['available'] >= due - 1e-9]
    unsold = [a for a in assets if kinds.get(a, 'security') == 'security' and a not in terms and a not in listed
              and after[a] != 0]
    summary = {
        'pnl': pnl['pnl_orders'].sum(), 'pnl_without_orders': pnl['pnl'].sum(), 'nav_after': nav_after,
        'return': nav_after / state.nav - 1.0,
        'untrusted_orders': float((pnl['untrusted'].abs() * pnl['price'] * rate).sum()),
        'redemption': redeemed, 'swing_benefit': redeemed * swing, 'in_kind': in_kind, 'cash_due': due,
        'payment_date': payment, 'last_payment': last, 'deferred': due - redemptions.iloc[0],
        'available': coverage.at[last, 'available'],
        'coverage': ratio.min() if ratio.notna().any() else np.inf,
        'shortfall': max(gap.max(), 0.0),
        'covered_on': covered.index[0] if len(covered) else pd.NaT,
        'redeemable': coverage.at[payment, 'available'] / nav_after if nav_after else np.nan,
        'without_volume': float(sum(after[a] * shocked_fund[a] for a in unsold)),
    }
    for name, flows in calls.items():
        summary[name] = float(flows.sum())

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
