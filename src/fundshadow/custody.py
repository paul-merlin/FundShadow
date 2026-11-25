"""Custody view: the fund by settlement date, beside the administrator view by trade date.

The strategy (:mod:`fundshadow.portfolio`) and the NAV (:mod:`fundshadow.fund`) follow the trades at their trade
date, as the fund administrator does to value the fund. The custodian sees them at their settlement date: between the
two, a trade is pending. Each execution has two legs, the securities and the cash, each moving at its own date:

* the **expected settlement date**, the trade date plus the settlement cycle of its market in business days
  (:func:`settlement_dates`, :data:`SETTLEMENT_CYCLES`), unless given;
* the **actual date** of each leg, from the custody statements: ``settled`` (the fund receives its leg: the securities
  of a purchase, the cash of a sale) and ``delivered`` (the fund gives its leg). Under delivery versus payment (DVP,
  the default) both legs move together, at ``settled``.

:func:`custody_view` gives at each valuation date the trades still pending, the settled positions and cash, the late
deliveries (failed settlements) and the settlement exposure to each counterparty:

* a pending DVP trade costs its replacement: if the counterparty fails, the fund deals again at the current price
  and loses the gain of the trade, ``max(q (P - p), 0)``;
* a pending trade whose leg the fund gave without receiving the other one (a free delivery, a payment without
  delivery: FX outside CLS, some target funds) exposes the whole amount due: the securities at their price, or the
  cash.

Without the actual dates, the view is a projection: every leg settles at its expected date. With them, a leg not
settled by ``as_of`` is failed if it was expected by then, and settles at its expected date otherwise.

Executions use the columns of :func:`fundshadow.portfolio.build_strategy`, plus optionally ``market`` (key of the
settlement cycle), ``settlement_date`` (expected), ``settled``, ``delivered``, ``dvp`` (True by default) and
``counterparty`` (the broker).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fundshadow.attribution import holdings

EUROPE = ((None, 2), ('2027-10-11', 1))
#: Settlement cycles of cash equities in business days, by market, as of November 2026; a cycle that changes is a
#: sequence of ``(start date, days)``. EU, EEA, UK and Switzerland move to T+1 on 11 October 2027; Brazil plans to
#: in 2028. ``'FX'`` is the spot cycle of the currencies. Check them against the market of each asset, and override
#: them for bonds, funds and other instruments.
SETTLEMENT_CYCLES = {
    'US': 1, 'CA': 1, 'MX': 1, 'AR': 1, 'IN': 1, 'CN': 1,
    'EU': EUROPE, 'GB': EUROPE, 'CH': EUROPE, 'NO': EUROPE, 'IS': EUROPE, 'LI': EUROPE,
    'JP': 2, 'HK': 2, 'AU': 2, 'KR': 2, 'TW': 2, 'SG': 2, 'BR': 2, 'ZA': 3,
    'FX': 2,
}


def _cycle(spec, day):
    if np.isscalar(spec):
        return int(spec)
    days = None
    for start, length in spec:
        if start is None or day >= pd.Timestamp(start):
            days = int(length)
    if days is None:
        raise ValueError('No settlement cycle at {}'.format(day.date()))
    return days


def settlement_dates(executions, markets=None, cycles=None, holidays=None):
    """Expected settlement date of each execution: its trade date plus the cycle of its market, in business days.

    :param markets: mapping from asset to market (a key of ``cycles``), used when ``executions`` has no column
        ``market``
    :param cycles: settlement cycles by market, :data:`SETTLEMENT_CYCLES` by default
    :param holidays: mapping from market to its holidays (dates without settlement), weekends excluded anyway
    :return: Series of dates, aligned on ``executions``
    """
    cycles = SETTLEMENT_CYCLES if cycles is None else cycles
    if 'market' in executions:
        market = executions['market']
    else:
        market = executions['asset'].map(markets or {})
    unknown = sorted(set(market[market.isna() | ~market.isin(list(cycles))].astype(str)))
    if unknown:
        raise ValueError('No settlement cycle for the markets {}'.format(unknown))
    days = pd.to_datetime(executions['timestamp']).dt.normalize()
    result = []
    for day, key in zip(days, market):
        closed = np.array((holidays or {}).get(key, []), dtype='datetime64[D]')
        start = np.datetime64(day.date(), 'D')
        result.append(np.busday_offset(start, _cycle(cycles[key], day), roll='forward', holidays=closed))
    return pd.Series(pd.to_datetime(np.array(result, dtype='datetime64[D]')), index=executions.index)


@dataclass
class CustodyView:
    """Result of :func:`custody_view`.

    ``pending`` has one row per valuation date and pending execution: ``date``, ``execution`` (index of the
    execution), ``asset``, ``counterparty``, ``securities`` (quantity still to receive, negative to deliver),
    ``cash`` (amount still to receive in the settlement currency, negative to pay), ``currency``, ``expected``
    (settlement date), ``late`` (business days past the expected date), ``dvp`` and ``exposure`` (fund currency).
    ``securities`` are the settled positions (dates x assets), ``exposures`` the settlement exposure by
    counterparty (dates x counterparties), and ``cash`` the settled cash by currency (dates x currencies), when the
    history of the fund is given.
    """
    pending: pd.DataFrame
    securities: pd.DataFrame
    exposures: pd.DataFrame
    cash: pd.DataFrame = None

    @property
    def fails(self):
        """The pending legs past their expected settlement date."""
        return self.pending[self.pending['late'] > 0]

    def ladder(self, date):
        """Cash expected from the trades pending at ``date``, by expected settlement date and currency."""
        pending = self.pending[self.pending['date'] == pd.Timestamp(date)]
        return pending.groupby(['expected', 'currency'])['cash'].sum().unstack(fill_value=0.0)


def _end(actual, expected, as_of):
    """Date at which a leg settles: the actual date, else the expected one unless it is failed (NaT: not yet)."""
    if as_of is None:
        return actual.fillna(expected)
    as_of = pd.Timestamp(as_of)
    return actual.where(actual.notna(), expected.where(expected > as_of))


def custody_view(executions, strategy, fund_currency, as_of=None, history=None, flow_cycle=None, markets=None,
                 cycles=None, holidays=None):
    """Trades pending settlement, settled positions and cash, failed settlements and settlement exposure.

    :param executions: the executions given to :func:`fundshadow.portfolio.build_strategy` for ``strategy``, with
        the settlement columns described in the module
    :param as_of: date of the custody statements that give ``settled`` and ``delivered``; None to project every
        leg without an actual date at its expected date
    :param history: result of :func:`fundshadow.fund.run_fund`, to get the settled cash by currency
    :param flow_cycle: settlement cycle of the subscriptions and redemptions of the fund, in business days (with
        ``history``)
    :param markets: see :func:`settlement_dates`, used when ``executions`` has no ``settlement_date``, as
        ``cycles`` and ``holidays``
    :rtype: CustodyView
    """
    executions = executions[executions['quantity'] != 0]
    dates = strategy.dates
    expected = (pd.to_datetime(executions['settlement_date']) if 'settlement_date' in executions
                else settlement_dates(executions, markets, cycles, holidays))
    dvp = executions['dvp'].fillna(True).astype(bool) if 'dvp' in executions else pd.Series(True, executions.index)
    nat = pd.Series(pd.NaT, index=executions.index, dtype='datetime64[ns]')
    settled = pd.to_datetime(executions['settled']) if 'settled' in executions else nat
    delivered = pd.to_datetime(executions['delivered']) if 'delivered' in executions else nat
    delivered = delivered.where(~dvp | delivered.notna(), settled)  # DVP: both legs at once
    received_end = _end(settled, expected, as_of)
    given_end = _end(delivered, expected, as_of)
    quantity = executions['quantity'].astype(float)
    buy = quantity > 0
    securities_end = received_end.where(buy, given_end)
    cash_end = given_end.where(buy, received_end)

    costs = executions['costs'].astype(float).fillna(0.0) if 'costs' in executions else 0.0
    rate = executions['fx'].astype(float).fillna(1.0) if 'fx' in executions else 1.0
    currency = executions['asset'].map(lambda asset: fund_currency)
    if 'settlement_currency' in executions:
        currency = executions['settlement_currency'].fillna(currency)
    cash = -(executions['price'].astype(float) * quantity + costs) * rate  # in the settlement currency

    # the trades in the fund currency, at their execution: quantity and net price in current units
    main = strategy.trades[~strategy.trades['fx_leg'] & ~strategy.trades['corporate']].set_index('execution')
    main = main.reindex(np.arange(len(executions)))
    trade_quantity, trade_price = main['quantity'].to_numpy(float), main['price'].to_numpy(float)
    closes = strategy.closes.ffill()
    counterparty = (executions['counterparty'].fillna('') if 'counterparty' in executions
                    else pd.Series('', index=executions.index))

    traded = pd.to_datetime(executions['timestamp']).to_numpy()
    far = np.datetime64('2262-01-01')
    sec_end = securities_end.fillna(pd.Timestamp(far)).to_numpy()
    cash_end_ = cash_end.fillna(pd.Timestamp(far)).to_numpy()
    expected_day = expected.to_numpy().astype('datetime64[D]')
    labels, assets = executions.index.to_numpy(), executions['asset'].to_numpy()
    rows = []
    for date in dates:
        now = np.datetime64(date)
        sec_open = sec_end > now
        cash_open = cash_end_ > now
        live = (traded <= now) & (sec_open | cash_open)
        for k in np.flatnonzero(live):
            price = closes.at[date, assets[k]] if assets[k] in closes else np.nan
            gain = trade_quantity[k] * (price - trade_price[k])
            ours_given = (not cash_open[k]) if buy.iat[k] else (not sec_open[k])
            theirs_open = sec_open[k] if buy.iat[k] else cash_open[k]
            if ours_given and theirs_open:  # the fund gave its leg and waits for the other one
                exposure = trade_quantity[k] * price if buy.iat[k] else -trade_quantity[k] * trade_price[k]
            elif not ours_given and theirs_open:
                exposure = max(gain, 0.0)
            else:
                exposure = 0.0  # the fund owes its leg
            day = np.datetime64(date.date(), 'D')
            late = max(int(np.busday_count(expected_day[k], day)), 0) if day > expected_day[k] else 0
            rows.append((date, labels[k], assets[k], counterparty.iat[k],
                         quantity.iat[k] if sec_open[k] else 0.0, cash.iat[k] if cash_open[k] else 0.0,
                         currency.iat[k], pd.Timestamp(expected_day[k]), late, bool(dvp.iat[k]), exposure))
    pending = pd.DataFrame(rows, columns=['date', 'execution', 'asset', 'counterparty', 'securities', 'cash',
                                          'currency', 'expected', 'late', 'dvp', 'exposure'])

    held = holdings(strategy.trades, strategy.closes, strategy.ratios) if not strategy.trades.empty else \
        pd.DataFrame(index=dates)
    waiting = pending.pivot_table(index='date', columns='asset', values='securities', aggfunc='sum')
    securities = held.sub(waiting.reindex(index=dates, columns=held.columns).fillna(0.0))
    exposures = pending.pivot_table(index='date', columns='counterparty', values='exposure', aggfunc='sum')
    exposures = exposures.reindex(dates).fillna(0.0)

    settled_cash = None
    if history is not None:
        names = sorted(set(currency) | {fund_currency})
        value = (held * strategy.closes[held.columns].ffill()).sum(axis=1) if len(held.columns) else 0.0
        book = pd.DataFrame(0.0, index=dates, columns=names)
        book[fund_currency] = history.fund['aum'] - value - history.fund['overlay_value']
        for name in names:
            if name != fund_currency and name in held:
                book[name] = held[name]
        unsettled = pending.pivot_table(index='date', columns='currency', values='cash', aggfunc='sum')
        settled_cash = book - unsettled.reindex(index=dates, columns=names).fillna(0.0)
        if flow_cycle:
            flows = history.fund['flow'].iloc[1:]
            flows = flows[flows != 0]
            ends = pd.to_datetime(np.busday_offset(flows.index.to_numpy().astype('datetime64[D]'), flow_cycle,
                                                   roll='forward'))
            for day, amount, end in zip(flows.index, flows.to_numpy(), ends):
                window = (dates >= day) & (dates.normalize() < end)
                settled_cash.loc[window, fund_currency] -= amount
    return CustodyView(pending=pending, securities=securities, exposures=exposures, cash=settled_cash)
