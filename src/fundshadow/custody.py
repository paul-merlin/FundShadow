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

A target fund settles at the dates of its prospectus, often later for a redemption than for a subscription: give it
its own cycle, ``{'buy': 2, 'sell': 4}`` for instance (:func:`settlement_dates`), and ``dvp=False`` when the
subscription is paid before the shares are registered. The cash of a corporate action given with a payment date
(``payment_date``, :func:`fundshadow.portfolio.build_strategy`) is a receivable from its ex-date to its payment date:
counted in the NAV, not in the settled cash.

Executions use the columns of :func:`fundshadow.portfolio.build_strategy`, plus optionally ``market`` (key of the
settlement cycle), ``settlement_date`` (expected), ``settled``, ``delivered``, ``dvp`` (True by default) and
``counterparty`` (the broker).

:func:`csdr_penalties` gives the cash penalties of the failed settlements under the settlement discipline of CSDR,
paid by the party that fails (``failed_by``) to the other; :func:`market_claims` the cash of the distributions that a
trade not settled by the record date leaves with the wrong party, moved back by the depository.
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


def _cycle(spec, day, buy=True):
    if isinstance(spec, dict):
        spec = spec['buy' if buy else 'sell']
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
    """Expected settlement date of each execution: its trade date plus the cycle of its asset or of its market, in
    business days.

    A cycle is a number of days, a sequence of ``(start date, days)`` when it changes, or a dict ``{'buy': cycle,
    'sell': cycle}`` when purchases and sales settle differently: a target fund settles its subscriptions and its
    redemptions at the dates set by its prospectus, for instance ``{'buy': 2, 'sell': 4}``.

    :param markets: mapping from asset to market (a key of ``cycles``), used when ``executions`` has no column
        ``market``
    :param cycles: settlement cycles by asset or by market, :data:`SETTLEMENT_CYCLES` by default; the cycle of an
        asset, when given, comes before the cycle of its market. To add the cycles of some assets to the markets,
        pass ``{**SETTLEMENT_CYCLES, 'FUND_X': {'buy': 2, 'sell': 4}}``
    :param holidays: mapping from asset or market to its holidays (dates without settlement), weekends excluded
        anyway
    :return: Series of dates, aligned on ``executions``
    """
    cycles = SETTLEMENT_CYCLES if cycles is None else cycles
    holidays = holidays or {}
    if 'market' in executions:
        market = executions['market']
    else:
        market = executions['asset'].map(markets or {})
    key = executions['asset'].where(executions['asset'].isin(list(cycles)), market)
    unknown = sorted(set(key[key.isna() | ~key.isin(list(cycles))].astype(str)))
    if unknown:
        raise ValueError('No settlement cycle for the markets {}'.format(unknown))
    days = pd.to_datetime(executions['timestamp']).dt.normalize()
    buys = executions['quantity'].to_numpy(float) > 0 if 'quantity' in executions else np.ones(len(days), bool)
    result = []
    for day, asset, name, buy in zip(days, executions['asset'], key, buys):
        closed = np.array(holidays.get(asset, holidays.get(name, [])), dtype='datetime64[D]')
        start = np.datetime64(day.date(), 'D')
        result.append(np.busday_offset(start, _cycle(cycles[name], day, buy), roll='forward', holidays=closed))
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
    history of the fund is given. ``receivables`` has one row per valuation date and corporate action whose cash is
    not paid yet (:attr:`fundshadow.portfolio.Strategy.payments`): ``date``, ``asset``, ``ex_date``, ``cash``,
    ``currency`` and ``expected`` (payment date).
    """
    pending: pd.DataFrame
    securities: pd.DataFrame
    exposures: pd.DataFrame
    cash: pd.DataFrame = None
    receivables: pd.DataFrame = None

    @property
    def fails(self):
        """The pending legs past their expected settlement date."""
        return self.pending[self.pending['late'] > 0]

    def ladder(self, date):
        """Cash expected from the trades pending at ``date`` and from the corporate actions not paid yet, by expected
        date and currency."""
        date = pd.Timestamp(date)
        frames = [self.pending[self.pending['date'] == date]]
        if self.receivables is not None:
            frames.append(self.receivables[self.receivables['date'] == date])
        due = pd.concat([frame[['expected', 'currency', 'cash']] for frame in frames if len(frame)] or
                        [frames[0][['expected', 'currency', 'cash']]])
        return due.groupby(['expected', 'currency'])['cash'].sum().unstack(fill_value=0.0)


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
        ``history``), or a dict ``{'subscription': days, 'redemption': days}``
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

    receivables = _receivables(strategy.payments, dates)

    settled_cash = None
    if history is not None:
        names = sorted(set(currency) | set(receivables['currency']) | {fund_currency})
        value = (held * strategy.closes[held.columns].ffill()).sum(axis=1) if len(held.columns) else 0.0
        book = pd.DataFrame(0.0, index=dates, columns=names)
        book[fund_currency] = history.fund['aum'] - value - history.fund['overlay_value']
        for name in names:
            if name != fund_currency and name in held:
                book[name] = held[name]
        legs = [frame[['date', 'currency', 'cash']] for frame in (pending, receivables) if len(frame)]
        unsettled = pd.concat(legs) if legs else pending[['date', 'currency', 'cash']]
        unsettled = unsettled.pivot_table(index='date', columns='currency', values='cash', aggfunc='sum')
        settled_cash = book - unsettled.reindex(index=dates, columns=names).fillna(0.0)
        if flow_cycle:
            flows = history.fund['flow'].iloc[1:]
            flows = flows[flows != 0]
            if isinstance(flow_cycle, dict):
                days = np.where(flows.to_numpy() > 0, flow_cycle['subscription'], flow_cycle['redemption'])
            else:
                days = np.full(len(flows), int(flow_cycle))
            ends = pd.to_datetime(np.busday_offset(flows.index.to_numpy().astype('datetime64[D]'), days,
                                                   roll='forward'))
            for day, amount, end in zip(flows.index, flows.to_numpy(), ends):
                window = (dates >= day) & (dates.normalize() < end)
                settled_cash.loc[window, fund_currency] -= amount
    return CustodyView(pending=pending, securities=securities, exposures=exposures, cash=settled_cash,
                       receivables=receivables)


def _receivables(payments, dates):
    """The cash of the corporate actions booked at their ex-date and not paid yet, at each valuation date."""
    columns = ['date', 'asset', 'ex_date', 'cash', 'currency', 'expected']
    if payments is None or payments.empty:
        return pd.DataFrame(columns=columns).astype({'cash': float})
    rows = []
    for date in dates:
        due = payments[(payments['date'] <= date) & (payments['payment_date'] > date.normalize())]
        rows.extend((date, row.asset, row.date, row.cash, row.currency, row.payment_date)
                    for row in due.itertuples())
    return pd.DataFrame(rows, columns=columns).astype({'cash': float})


#: Daily penalty rates of the settlement fails under CSDR (Delegated Regulation (EU) 2017/389, Annex), as a fraction
#: of the value of the securities failed, by category; unchanged since February 2022 as of November 2026 (ESMA
#: proposed new rates in October 2025). A fail for lack of cash pays the overnight lending rate of the central bank of
#: the currency, over 365 days, floored at 0 (``cash_rates``).
CSDR_RATES = {
    'liquid_share': 1.0e-4, 'illiquid_share': 0.5e-4, 'sme_share': 0.25e-4, 'sovereign_debt': 0.10e-4,
    'debt': 0.20e-4, 'sme_debt': 0.15e-4, 'other': 0.5e-4,
}
#: Markets whose central securities depositories apply the penalties of CSDR: the EU and the EEA
EEA = ('EU', 'NO', 'IS', 'LI')


def _fails(custody):
    """Failed legs, with the business days of fail added since the previous row of the same execution."""
    fails = custody.pending[custody.pending['late'] > 0].sort_values(['execution', 'date'])
    added = fails['late'] - fails.groupby('execution')['late'].shift().fillna(0)
    return fails.assign(days=added)


def csdr_penalties(custody, executions, strategy, categories=None, cash_rates=None, rates=None, markets=EEA):
    """Cash penalties of the failed settlements under CSDR, by failed leg and valuation date.

    The party that fails pays the penalty to the other, every business day of the fail: on the value of the
    securities at the price of the day for a lack of securities, on the cash for a lack of cash. Who fails comes from
    the custody statements, the column ``failed_by`` of the executions (``'fund'`` or ``'counterparty'``, the
    counterparty by default). A purchase failed by the counterparty, or a sale failed by the fund, lacks securities;
    a purchase failed by the fund, or a sale failed by the counterparty, lacks cash.

    :param custody: result of :func:`custody_view` with the custody statements (``as_of``)
    :param executions: the executions given to :func:`custody_view`, with ``market`` (only the markets of
        ``markets`` apply the penalties) and optionally ``failed_by``
    :param categories: category of each asset (keys of ``rates``), ``'liquid_share'`` by default
    :param cash_rates: overnight lending rate of the central bank by currency, annual, decimal
    :param rates: penalty rates by category, :data:`CSDR_RATES` by default
    :return: DataFrame with ``date``, ``execution``, ``asset``, ``counterparty``, ``lack`` (``'securities'`` or
        ``'cash'``), ``days``, ``penalty`` and ``currency`` (the fund currency for a lack of securities, the
        settlement currency for a lack of cash), and ``amount`` (received by the fund, negative when it pays)
    """
    rates = CSDR_RATES if rates is None else rates
    fails = _fails(custody)
    columns = ['date', 'execution', 'asset', 'counterparty', 'lack', 'days', 'penalty', 'currency', 'amount']
    rows = []
    closes = strategy.closes.ffill()
    for row in fails.itertuples():
        execution = executions.loc[row.execution]
        if 'market' in executions and execution['market'] not in markets:
            continue
        failed_by = execution['failed_by'] if 'failed_by' in executions else 'counterparty'
        failed_by = 'counterparty' if pd.isna(failed_by) else failed_by
        buy = execution['quantity'] > 0
        lack = 'securities' if buy == (failed_by == 'counterparty') else 'cash'
        if lack == 'securities':
            category = (categories or {}).get(row.asset, 'liquid_share')
            value = abs(execution['quantity']) * closes.at[row.date, row.asset]
            penalty, currency = rates[category] * value * row.days, None
        else:
            rate = max(float((cash_rates or {}).get(row.currency, 0.0)), 0.0)
            # the cash leg still due, in the settlement currency
            penalty, currency = rate / 365.0 * abs(row.cash) * row.days, row.currency
        sign = -1.0 if failed_by == 'fund' else 1.0
        rows.append((row.date, row.execution, row.asset, row.counterparty, lack, row.days, penalty, currency,
                     sign * penalty))
    return pd.DataFrame(rows, columns=columns)


def market_claims(executions, corporate, strategy, record_lag=1):
    """Market claims: the cash of a distribution paid to the wrong party because a trade did not settle by the record
    date, and moved back by the depository after the payment date.

    The trade date gives the entitlement: a purchase before the ex-date entitles the fund, even if the shares reach
    it after the record date; the issuer then pays the seller, who owes the fund the claim. A sale before the
    ex-date that the fund has not delivered by the record date gives it a cash it owes the buyer.

    :param executions: the executions, with their settlement date: ``settled`` (actual), else ``settlement_date``
        (expected); without either, the trade is taken as not settled
    :param corporate: the corporate actions given to :func:`fundshadow.portfolio.build_strategy`, optionally with
        ``record_date`` and ``payment_date``
    :param record_lag: business days from the ex-date to the record date when it is not given: 1 for a T+2 market,
        0 for a T+1 market
    :return: DataFrame with ``execution``, ``asset``, ``counterparty``, ``ex_date``, ``record_date``, ``quantity``,
        ``amount`` (fund currency, positive when the fund receives the claim) and ``payment_date``
    """
    columns = ['execution', 'asset', 'counterparty', 'ex_date', 'record_date', 'quantity', 'amount', 'payment_date']
    nat = pd.Series(pd.NaT, index=executions.index, dtype='datetime64[ns]')
    when = pd.to_datetime(executions['settled']) if 'settled' in executions else nat
    if 'settlement_date' in executions:
        when = when.fillna(pd.to_datetime(executions['settlement_date']))
    traded = pd.to_datetime(executions['timestamp']).dt.normalize()
    def amount(event, name):
        value = event.get(name)
        return 0.0 if value is None or pd.isna(value) else float(value)

    rows = []
    for event in corporate.to_dict('records'):
        # cash per share, net of the tax withheld and of what the holder pays
        per_share = amount(event, 'dividend') - amount(event, 'withheld') - amount(event, 'paid')
        if per_share == 0.0:
            continue
        ex = pd.Timestamp(event['date']).normalize()
        record = event.get('record_date')
        if record is None or pd.isna(record):
            record = pd.Timestamp(np.busday_offset(np.datetime64(ex.date(), 'D'), record_lag, roll='forward'))
        payment = event.get('payment_date')
        concerned = (executions['asset'] == event['asset']) & (traded < ex) & (when.isna() | (when > record))
        for label in executions.index[concerned]:
            quantity = float(executions.at[label, 'quantity'])
            counterparty = executions.at[label, 'counterparty'] if 'counterparty' in executions else ''
            rows.append((label, event['asset'], counterparty, ex, pd.Timestamp(record), quantity,
                         quantity * per_share, pd.Timestamp(payment) if payment is not None and pd.notna(payment)
                         else pd.NaT))
    return pd.DataFrame(rows, columns=columns)
