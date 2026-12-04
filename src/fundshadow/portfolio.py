"""Asset side of the fund: from executions in local currency to a strategy in the fund currency (Section 2.1).

A strategy is a set of trades in the fund currency, ready for :func:`fundshadow.attribution.decompose`:

* each execution becomes a trade of the asset at its net price (costs included) converted into the fund currency;
* an execution settled in a foreign currency also opens or moves a balance in that currency. The balance is an asset
  valued at its exchange rate: the settlement leg is a trade of the currency at the close rate, so it carries no
  execution PnL, and the PnL of the balance is a holding PnL;
* corporate actions rescale the positions (price ratios) and are booked as fictitious trades at the close of their
  ex-date (Appendix B of the paper).

Cash in the fund currency is not an asset: it funds the strategy.

Inputs
------
``prices``
    DataFrame of close prices in the local currency of each asset, indexed by date, one column per asset.
``fx``
    DataFrame of exchange rates indexed by date, one column per currency, each giving the value of one unit of the
    currency in a common numeraire (for instance EUR per unit). The fund currency must be one of the columns. An
    amount ``a`` in currency ``c`` is worth ``a * fx[c] / fx[fund_currency]`` in the fund currency.
``currencies``
    Mapping from asset to its local currency. A currency is itself an asset (an explicit FX trade or a balance), its
    local currency is the fund currency and its price is its exchange rate.
``executions``
    DataFrame with columns ``timestamp``, ``asset``, ``quantity`` (positive for a buy), ``price`` (gross execution
    price in the local currency) and optionally ``costs`` (explicit costs in the local currency, taxes and brokerage),
    ``settlement_currency`` (the local currency by default) and ``fx`` (price of one unit of the local currency in
    the settlement currency at execution, 1 by default).
``corporate``
    DataFrame of corporate actions, given by what the holder receives per share held, as the issuer announces it:
    ``date`` (the ex-date), ``asset`` and optionally

    * ``shares``: shares held after the event per share held before (1 by default): 2 for a 2-for-1 split, 0.1 for
      a 1-for-10 reverse split, 1.1 for one free share for ten, 0 for a redemption;
    * ``dividend``: gross cash distributed per share held, in the local currency of the asset (0 by default);
    * ``withheld``: the part of the dividend not received, taxes or fees, per share held (0 by default);
    * ``paid``: cash paid per share held, for a rights issue (0 by default): 0.25 times the subscription price for
      one new share for four, with ``shares = 1.25``;
    * ``spinoff_asset`` and ``spinoff_shares``: shares of the spun-off asset received per share held;
    * ``ratio``: the close before the event over the close after it. It is derived from the other columns and the
      close of the ex-date ``P``, ``shares + (dividend - paid + spinoff_shares * P_spinoff) / P``; give it only to
      impose another value, for instance for a spin-off whose new asset has no price at its ex-date;
    * ``payment_date``: the date the cash is paid. From the ex-date to the payment date, the cash is a receivable: in
      the NAV, but not in the account at the custodian (:attr:`Strategy.payments`).

    See :func:`corporate_trades` for the fictitious trades they become.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADE_COLUMNS = ['timestamp', 'asset', 'quantity', 'price', 'costs', 'corporate', 'fx_leg', 'execution']


@dataclass
class Strategy:
    """Trades, closes and corporate action ratios of a strategy, in the fund currency.

    ``trades`` has the columns of ``TRADE_COLUMNS``: ``price`` is the net price in the fund currency, ``costs`` the
    explicit costs in the fund currency (already in the net price), ``corporate`` flags the fictitious trades of
    corporate actions, ``fx_leg`` the settlement legs in foreign currencies, and ``execution`` identifies the
    execution (or corporate action trade) a trade comes from: a settlement leg has the id of its trade.

    ``payments`` lists the cash of the corporate actions given with a payment date after their ex-date, one row by
    event and currency: ``date`` (ex-date, as booked), ``payment_date``, ``asset``, ``currency`` and ``cash`` (amount
    in that currency, positive when received). None when no payment date is given.

    ``corporate`` holds the corporate actions processed, with the ``ratio``, ``obtained`` and ``cash`` of
    :func:`corporate_trades` and, in ``source``, the index of the row given to :func:`build_strategy`. None without
    corporate actions.
    """
    trades: pd.DataFrame
    closes: pd.DataFrame
    ratios: pd.DataFrame
    payments: pd.DataFrame = None
    corporate: pd.DataFrame = None

    @property
    def dates(self):
        return self.closes.index

    def subset(self, mask):
        """Sub-strategy made of the trades selected by ``mask`` (same closes and ratios)."""
        return Strategy(self.trades[mask].reset_index(drop=True), self.closes, self.ratios)


def fund_closes(prices, fx, currencies, fund_currency, dates):
    """Close prices in the fund currency at the valuation dates, assets and currencies.

    Missing prices (holidays) take the last known value. A currency column is its exchange rate against the fund
    currency."""
    dates = pd.DatetimeIndex(dates)
    fx = fx.reindex(fx.index.union(dates)).ffill().reindex(dates)
    if fx[fund_currency].isna().any():
        raise ValueError('Missing exchange rates of the fund currency')
    prices = prices.reindex(prices.index.union(dates)).ffill().reindex(dates)
    columns = {}
    for currency in fx.columns:
        if currency != fund_currency:
            columns[currency] = fx[currency] / fx[fund_currency]
    for asset in prices.columns:
        if asset in columns or asset == fund_currency:
            continue
        currency = currencies.get(asset, fund_currency)
        columns[asset] = prices[asset] * fx[currency] / fx[fund_currency]
    return pd.DataFrame(columns, index=dates)


def _valuation_index(dates, timestamps):
    j = dates.searchsorted(pd.DatetimeIndex(timestamps), side='left')
    if (j == len(dates)).any():
        raise ValueError('Some trades happen after the last valuation date')
    return j


def _with_legs(trades_lc, closes, fx_rate, fund_currency, corporate, ids):
    """Trades in the fund currency and their settlement legs.

    ``trades_lc`` holds ``j`` (valuation index), ``asset``, ``quantity``, ``net_lc`` (net price in the local
    currency), ``costs_lc``, ``fx`` (local -> settlement at execution), ``currency`` and ``settlement_currency``.
    The settlement amount ``net_lc * quantity * fx`` is converted into the fund currency at the close rate of the
    settlement currency."""
    to_fund = fx_rate.to_numpy()
    columns = {c: k for k, c in enumerate(fx_rate.columns)}
    j = trades_lc['j'].to_numpy()
    settle_rate = to_fund[j, trades_lc['settlement_currency'].map(columns).to_numpy()]
    timestamps = trades_lc['timestamp'].to_numpy()
    main = pd.DataFrame({
        'timestamp': timestamps, 'asset': trades_lc['asset'].to_numpy(),
        'quantity': trades_lc['quantity'].to_numpy(float),
        'price': trades_lc['net_lc'].to_numpy(float) * trades_lc['fx'].to_numpy(float) * settle_rate,
        'costs': trades_lc['costs_lc'].to_numpy(float) * trades_lc['fx'].to_numpy(float) * settle_rate,
        'corporate': corporate, 'fx_leg': False, 'execution': ids})
    foreign = (trades_lc['settlement_currency'] != fund_currency).to_numpy() & (main['price'].to_numpy() != 0)
    legs = pd.DataFrame({
        'timestamp': timestamps[foreign], 'asset': trades_lc['settlement_currency'].to_numpy()[foreign],
        'quantity': -(trades_lc['net_lc'] * trades_lc['quantity'] * trades_lc['fx']).to_numpy(float)[foreign],
        'price': settle_rate[foreign], 'costs': 0.0, 'corporate': corporate, 'fx_leg': True,
        'execution': ids[foreign]})
    return pd.concat([main, legs], ignore_index=True)


def execution_trades(executions, closes, fx_rate, currencies, fund_currency):
    """Trades of the executions and their settlement legs, in the fund currency."""
    executions = executions[executions['quantity'] != 0]
    dates = closes.index
    quantity = executions['quantity'].astype(float)
    costs = executions['costs'].astype(float).fillna(0.0) if 'costs' in executions else pd.Series(0.0, executions.index)
    currency = executions['asset'].map(lambda asset: currencies.get(asset, fund_currency))
    settlement = (executions['settlement_currency'].fillna(currency) if 'settlement_currency' in executions
                  else currency)
    trades_lc = pd.DataFrame({
        'timestamp': pd.to_datetime(executions['timestamp']).to_numpy(), 'asset': executions['asset'].to_numpy(),
        'j': _valuation_index(dates, executions['timestamp']), 'quantity': quantity.to_numpy(),
        # costs raise the price of a purchase and lower the price of a sale
        'net_lc': (executions['price'].astype(float) + costs / quantity).to_numpy(), 'costs_lc': costs.to_numpy(),
        'fx': (executions['fx'].astype(float).fillna(1.0) if 'fx' in executions
               else pd.Series(1.0, executions.index)).to_numpy(),
        'currency': currency.to_numpy(), 'settlement_currency': settlement.to_numpy()})
    return _with_legs(trades_lc, closes, fx_rate, fund_currency, corporate=False, ids=np.arange(len(trades_lc)))


CORPORATE_DEFAULTS = {'shares': 1.0, 'dividend': 0.0, 'withheld': 0.0, 'paid': 0.0, 'spinoff_shares': 0.0}
LEGACY_CORPORATE = ['obtained', 'cash', 'spinoff_obtained']


def _corporate_frame(corporate):
    legacy = [column for column in LEGACY_CORPORATE if column in corporate]
    if legacy:
        raise ValueError('Corporate actions are given by what the holder receives per share held: shares, dividend, '
                         'withheld, paid, spinoff_shares (columns {} are no longer used)'.format(legacy))
    corporate = corporate.copy()
    for column, default in CORPORATE_DEFAULTS.items():
        corporate[column] = corporate[column].astype(float).fillna(default) if column in corporate else default
    for column in ('spinoff_asset', 'ratio'):
        if column not in corporate:
            corporate[column] = np.nan
    corporate['source'] = corporate.index
    corporate = corporate.reset_index(drop=True)
    corporate['date'] = pd.to_datetime(corporate['date'])
    corporate['payment_date'] = (pd.to_datetime(corporate['payment_date']).dt.normalize()
                                 if 'payment_date' in corporate else pd.NaT)
    corporate['event'] = np.arange(len(corporate))
    return corporate


def _corporate_ratios(corporate, local, fx_daily, currencies, fund_currency, traded_assets):
    """The ``ratio``, ``obtained``, ``cash`` and ``spinoff_obtained`` of :func:`corporate_trades`, from what the
    holder receives and the close of the ex-date ``P`` in local currency: ``ratio = shares + (dividend - paid +
    spinoff_shares * P_spinoff) / P`` unless given, ``cash = 1 + (dividend - withheld - paid) / P``."""
    def rate(day, asset):
        return fx_daily.at[day, currencies.get(asset, fund_currency)]

    close = np.array([local.at[day, asset] for day, asset in zip(corporate['date'], corporate['asset'])], float)
    spinoff = np.zeros(len(corporate))
    for k, event in enumerate(corporate.itertuples()):
        if isinstance(event.spinoff_asset, str) and event.spinoff_shares > 0:
            new = event.spinoff_asset
            price = local.at[event.date, new] if new in local else np.nan
            spinoff[k] = event.spinoff_shares * price * rate(event.date, new) / rate(event.date, event.asset)
    cash = (corporate['dividend'] - corporate['withheld'] - corporate['paid']).to_numpy()
    value = (corporate['dividend'] - corporate['paid']).to_numpy() + spinoff
    given = corporate['ratio'].notna().to_numpy()
    missing = (~given & np.isnan(value)) | (((~given & (value != 0)) | (cash != 0)) & ~(close > 0))
    held = corporate['asset'].isin(traded_assets).to_numpy()
    if (missing & held).any():
        rows = corporate[missing & held]
        raise ValueError('No close price at the ex-date to value the corporate actions of {}: give the price, or the '
                         'ratio'.format(sorted(set(rows['asset']) | set(rows['spinoff_asset'].dropna()))))
    corporate, close, cash, value, given = (corporate[~missing].reset_index(drop=True), close[~missing],
                                            cash[~missing], value[~missing], given[~missing])  # never held
    with np.errstate(divide='ignore', invalid='ignore'):
        derived = corporate['shares'].to_numpy() + np.where(value != 0, value / close, 0.0)
        cash_ratio = 1.0 + np.where(cash != 0, cash / close, 0.0)
    return corporate.assign(ratio=np.where(given, corporate['ratio'], derived), obtained=corporate['shares'],
                            cash=cash_ratio, spinoff_obtained=corporate['spinoff_shares'])


def corporate_trades(position, event, close_lc, spinoff_close_lc):
    """Fictitious trades of a corporate action at the close of its ex-date, in the local currency.

    ``event`` holds the internal description of the event, derived by :func:`build_strategy` from what the holder
    receives: ``ratio``, ``obtained`` (the ``shares`` given), ``cash`` (``1 + (dividend - withheld - paid) / close``),
    ``spinoff_asset`` and ``spinoff_obtained`` (the ``spinoff_shares`` given). The position ``position`` carried
    from the previous close is rescaled by ``ratio`` (the close before divided by the close after). The shareholder then holds ``obtained`` shares per share held before and receives
    ``position * (cash - 1) * close`` in cash. The difference between ``ratio`` and ``obtained`` is a fictitious
    trade of ``position * (obtained - ratio)`` shares, priced so that it delivers the cash:

    * a cash dividend (``obtained = 1``, ``ratio = cash``) is a sale of ``position * (ratio - 1)`` shares at the
      close;
    * value withheld (taxes, fees) lowers the cash for the same ratio: the sale is below the close and books the
      loss as execution PnL;
    * a scrip dividend delivers shares without cash: a trade at price 0;
    * a rights issue (``cash < 1``, ``obtained > ratio``) is a purchase of the new shares at their subscription
      price, below the close;
    * a spin-off (``spinoff_obtained > 0``) delivers ``position * spinoff_obtained`` shares of the new asset, bought
      for the value lost by the parent beyond the cash, ``position * (ratio - cash) * close``, and the parent is
      sold for ``position * (ratio - 1) * close``.

    :return: list of ``(asset, quantity, price in local currency)``
    """
    trades = []
    quantity = position * (event.obtained - event.ratio)
    spinoff = bool(event.spinoff_asset) and event.spinoff_obtained > 0
    cash_flow = position * ((event.ratio - 1.0) if spinoff else (event.cash - 1.0)) * close_lc
    if quantity != 0:
        # cash received is -quantity * price
        trades.append((event.asset, quantity, -cash_flow / quantity))
    elif cash_flow != 0:
        raise ValueError('The corporate action of {} distributes cash but its ratio equals its shares: the ratio given '
                         'leaves out the cash'.format(event.asset))
    if spinoff:
        spun = position * event.spinoff_obtained
        trades.append((event.spinoff_asset, spun, position * (event.ratio - event.cash) * close_lc / spun))
    return trades


def _offset(lag):
    """Date offset of a price lag: an integer is a number of business days, 0 or None no lag."""
    if lag is None or (isinstance(lag, (int, np.integer)) and lag == 0):
        return None
    if isinstance(lag, (int, np.integer)):
        return pd.offsets.BDay(int(lag))
    return pd.tseries.frequencies.to_offset(lag) if isinstance(lag, str) else lag


def lagged_prices(prices, lags):
    """Prices as known at the valuation of the fund.

    The fund is valued with the last price known at its valuation: a target fund is often valued with its NAV of the
    previous business day (lag 1), sometimes with its NAV of the day (lag 0) or of two days before (lag 2). The price
    of an asset with the lag ``L`` dated ``d`` becomes known at ``d + L`` business days. A fund valued weekly or
    monthly only has a price at its own valuation dates: until the next one, the fund keeps its last known price.

    :param prices: close prices in local currency (NaN where the asset has no price, for instance between two NAVs
        of a weekly fund)
    :param lags: mapping from asset to its lag, an integer number of business days or a date offset; assets missing
        from the mapping have no lag
    """
    if not lags:
        return prices
    columns = {}
    for asset in prices.columns:
        series = prices[asset]
        offset = _offset(lags.get(asset, 0))
        if offset is not None:
            series = series.dropna()
            series = pd.Series(series.to_numpy(), index=series.index + offset, name=asset)
            series = series[~series.index.duplicated(keep='last')]
        columns[asset] = series
    return pd.DataFrame(columns).sort_index()


def build_strategy(executions, prices, fx, currencies, fund_currency, dates, corporate=None, corporate_cash='account',
                   lags=None):
    """Strategy of the fund from its executions and corporate actions.

    Within a valuation period, executions and corporate actions are processed in the order of their dates. A
    corporate action is processed at the close of its ex-date, on the position held before that day (the position
    carried from the previous valuation date plus the executions of the period before the ex-date), before the
    executions of the ex-date. It is ignored when that position is zero. When the fund is not valued every day, the
    executions of the period before an ex-date are expressed in the units after the event (quantity times the ratio,
    price divided by it), so that the positions at the valuation dates are right.

    :param dates: valuation dates (see :func:`fundshadow.fund.valuation_dates`)
    :param corporate_cash: currency in which the cash of corporate actions is settled. 'account' (default): in the
        local currency of the asset if the fund already holds an account in it, that is if an execution settled in
        that currency or a trade of that currency happened before, otherwise converted into the fund currency at the
        close, as a custodian does; 'local': always in the local currency; 'fund': always in the fund currency. A
        cash converted and paid after its ex-date (``payment_date``) stays in the local currency until the payment
        date, and is converted at the close rate of that date.
    :param lags: price lag by asset (see :func:`lagged_prices`), for instance 1 for a target fund whose NAV of the
        previous day is the last one known at the valuation of the fund. The ex-dates of its corporate actions are
        moved by the same lag.
    :rtype: Strategy
    """
    dates = pd.DatetimeIndex(dates)
    prices = lagged_prices(prices, lags)
    closes = fund_closes(prices, fx, currencies, fund_currency, dates)
    fx_rate = fx.reindex(fx.index.union(dates)).ffill().reindex(dates)
    fx_rate = fx_rate.div(fx_rate[fund_currency], axis=0)
    trades = execution_trades(executions, closes, fx_rate, currencies, fund_currency)
    ratios = pd.DataFrame(1.0, index=dates, columns=closes.columns)
    if corporate is None or len(corporate) == 0:
        return Strategy(trades[TRADE_COLUMNS], closes, ratios)

    corporate = _corporate_frame(corporate)
    if lags:
        offsets = corporate['asset'].map(lambda asset: _offset(lags.get(asset, 0)))
        corporate['date'] = [date if offset is None else date + offset
                             for date, offset in zip(corporate['date'], offsets)]
    corporate['date'] = pd.DatetimeIndex(corporate['date']).normalize()
    corporate['j'] = dates.searchsorted(corporate['date'], side='left')
    corporate = corporate[(corporate['j'] > 0) & (corporate['j'] < len(dates))]
    unknown = set(corporate['asset']) - set(closes.columns)
    if unknown & set(trades['asset']):
        raise ValueError('Corporate actions on assets without prices: {}'.format(
            sorted(unknown & set(trades['asset']))))
    corporate = corporate[~corporate['asset'].isin(unknown)]  # never held

    # prices and exchange rates at the ex-dates, which may fall between two valuation dates
    days = dates.union(pd.DatetimeIndex(corporate['date']).unique())
    local = prices.reindex(prices.index.union(days)).ffill()
    fx_daily = fx.reindex(fx.index.union(days)).ffill()
    fx_daily = fx_daily.div(fx_daily[fund_currency], axis=0)
    corporate = _corporate_ratios(corporate, local, fx_daily, currencies, fund_currency, set(trades['asset']))
    for row in corporate.itertuples():
        ratios.iat[row.j, ratios.columns.get_loc(row.asset)] *= row.ratio

    # positions are carried date by date: corporate trades of a date depend on the trades before it
    events = {j: list(group.sort_values('date', kind='stable').itertuples()) for j, group in corporate.groupby('j')}
    trade_j = _valuation_index(dates, trades['timestamp'])
    trade_day = pd.DatetimeIndex(trades['timestamp']).normalize()
    by_date = pd.DataFrame({'j': trade_j, 'asset': trades['asset'], 'quantity': trades['quantity']}).groupby(
        ['j', 'asset'])['quantity'].sum()
    traded = {j: group.droplevel(0).to_dict() for j, group in by_date.groupby(level=0)}
    # executions of the assets with corporate actions, by period, in the order of their dates
    concerned = trades['asset'].isin(set(corporate['asset'])).to_numpy() & ~trades['fx_leg'].to_numpy()
    in_period = {}
    for row in np.flatnonzero(concerned)[np.argsort(trade_day[concerned], kind='stable')]:
        in_period.setdefault((trade_j[row], trades['asset'].iat[row]), []).append(row)
    factor = np.ones(len(trades))

    positions, rows = {}, []
    for j in range(len(dates)):
        added, period_rows = {}, []
        for event in events.get(j, []):
            asset = event.asset
            moved = added.setdefault(asset, [])
            for row in in_period.get((j, asset), []):
                if row not in moved and trade_day[row] < event.date:
                    positions[asset] = positions.get(asset, 0.0) + trades['quantity'].iat[row] * factor[row]
                    moved.append(row)
            # what the period already brought to the position is expressed in the units after the event
            for row in moved:
                factor[row] *= event.ratio
            for row in period_rows:
                if row[1] == asset:
                    row[3] *= event.ratio
                    row[4] /= event.ratio
            position = positions.get(asset, 0.0)
            positions[asset] = position * event.ratio
            if position == 0:
                continue
            spinoff_close = local.at[event.date, event.spinoff_asset] if isinstance(event.spinoff_asset, str) else 0.0
            for traded_asset, quantity, price in corporate_trades(position, event, local.at[event.date, asset],
                                                                  spinoff_close):
                positions[traded_asset] = positions.get(traded_asset, 0.0) + quantity
                period_rows.append([event.date, traded_asset, j, quantity, price, event.event, event.payment_date])
        for asset, quantity in traded.get(j, {}).items():
            moved = added.get(asset, [])
            positions[asset] = positions.get(asset, 0.0) + quantity - sum(trades['quantity'].iat[row] for row in moved)
        rows.extend(period_rows)

    rescaled = factor != 1.0
    if rescaled.any():
        trades = trades.copy()
        trades.loc[rescaled, 'quantity'] *= factor[rescaled]
        trades.loc[rescaled, 'price'] /= factor[rescaled]

    payments = None
    if rows:
        frame = pd.DataFrame(rows, columns=['timestamp', 'asset', 'j', 'quantity', 'net_lc', 'event',
                                           'payment_date'])
        frame['currency'] = frame['asset'].map(lambda asset: currencies.get(asset, fund_currency))
        frame['settlement_currency'] = frame['currency']
        if corporate_cash == 'fund':
            in_fund = np.ones(len(frame), bool)
        elif corporate_cash == 'local':
            in_fund = np.zeros(len(frame), bool)
        elif corporate_cash == 'account':
            legs = trades['fx_leg'].to_numpy()
            opened = pd.Series(np.concatenate([trade_day[legs], trade_day]),
                               index=trades['asset'][legs].tolist() + trades['asset'].tolist()).groupby(level=0).min()
            opening = frame['currency'].map(opened)
            in_fund = (opening.isna() | (frame['timestamp'] <= opening)).to_numpy()
        else:
            raise ValueError("corporate_cash must be 'account', 'local' or 'fund'")
        # cash paid after the ex-date: a receivable in the local currency until the payment date, converted then
        frame['payment_date'] = pd.to_datetime(frame['payment_date'])
        later = (frame['payment_date'] > pd.DatetimeIndex(frame['timestamp']).normalize()).to_numpy()
        converted = in_fund & later & (frame['currency'] != fund_currency).to_numpy()
        in_fund = in_fund & ~converted
        frame.loc[in_fund, 'settlement_currency'] = fund_currency
        local_rate = np.array([fx_daily.at[day, currency] for day, currency in zip(frame['timestamp'],
                                                                                  frame['currency'])])
        frame['fx'] = np.where(in_fund, local_rate, 1.0)
        frame['costs_lc'] = 0.0
        first_id = trades['execution'].max() + 1 if len(trades) else 0
        ids = first_id + np.arange(len(frame))
        added = [_with_legs(frame, closes, fx_rate, fund_currency, corporate=True, ids=ids)]
        if later.any():
            payments, conversions = _payments(frame.assign(id=ids, converted=converted)[later],
                                              corporate.set_index('event')['asset'], fx_rate, fund_currency)
            added.append(conversions)
        trades = pd.concat([trades] + added, ignore_index=True)
    trades = trades.sort_values('timestamp', kind='stable').reset_index(drop=True)
    processed = corporate[['source', 'date', 'asset', 'ratio', 'obtained', 'cash', 'spinoff_asset',
                           'spinoff_obtained']].reset_index(drop=True)
    return Strategy(trades[TRADE_COLUMNS], closes, ratios, payments, processed)


def _payments(frame, event_asset, fx_rate, fund_currency):
    """Receivables of the corporate actions paid after their ex-date, and the conversion into the fund currency, at
    the payment date, of those the custodian converts."""
    frame = frame.assign(cash=-(frame['quantity'] * frame['net_lc'] * frame['fx']),
                         gross=(frame['quantity'] * frame['net_lc'] * frame['fx']).abs())
    keys = ['event', 'settlement_currency']
    payments = frame.groupby(keys, sort=False).agg(
        date=('timestamp', 'first'), payment_date=('payment_date', 'first'), cash=('cash', 'sum'),
        gross=('gross', 'sum'), converted=('converted', 'any'), id=('id', 'first')).reset_index()
    payments = payments[payments['cash'].abs() > 1e-12 * payments['gross']]  # a spin-off without cash
    payments['asset'] = payments['event'].map(event_asset)
    payments = payments.rename(columns={'settlement_currency': 'currency'})
    dates = fx_rate.index
    convert = payments[payments['converted'] & (payments['payment_date'] <= dates[-1])]
    j = dates.searchsorted(pd.DatetimeIndex(convert['payment_date']), side='left')
    column = convert['currency'].map({c: k for k, c in enumerate(fx_rate.columns)}).to_numpy(dtype=int)
    rates = fx_rate.to_numpy()[j, column]
    conversions = pd.DataFrame({
        'timestamp': convert['payment_date'].to_numpy(), 'asset': convert['currency'].to_numpy(),
        'quantity': -convert['cash'].to_numpy(float), 'price': rates, 'costs': 0.0, 'corporate': True,
        'fx_leg': True, 'execution': convert['id'].to_numpy()})
    columns = ['date', 'payment_date', 'asset', 'currency', 'cash']
    return payments[columns].sort_values('payment_date', kind='stable').reset_index(drop=True), conversions
