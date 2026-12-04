"""Checks of the inputs, and the reconciliation of the rebuilt NAV with the official one.

Mapping the data of a fund to the inputs of the toolbox is where errors come in: a time zone, a column of the wrong
sign, a price missing on the day of a trade. :func:`check_inputs` lists what it can detect before the run, each with
the fix to make; :func:`reconcile` compares the NAV rebuilt by :func:`fundshadow.fund.run_fund` with the official
NAV, date by date. A gap that appears at a date and stays is an event missing or wrong at that date (a trade, a
corporate action, a fee): ``jump`` shows where it enters.

Usage::

    issues = check_inputs(executions, prices, fx, currencies, 'EUR', dates, corporate, flows, share_classes)
    strategy = build_strategy(executions, prices, fx, currencies, 'EUR', dates, corporate)
    history = run_fund(strategy, flows, share_classes, fx, 'EUR')
    table = reconcile(history, official)
    reconciliation_summary(table)
"""
import numpy as np
import pandas as pd

LEVELS = ('error', 'warning')


def _issue(issues, level, source, message, fix):
    issues.append((level, source, message, fix))


def _missing(frame, columns, source, issues):
    missing = [column for column in columns if column not in frame]
    if missing:
        _issue(issues, 'error', source, 'missing columns {}'.format(missing),
               'rename the columns of {} to {}'.format(source, columns))
    return bool(missing)


def _sample(values, size=5):
    values = list(values)
    return '{}{}'.format(values[:size], ' and {} more'.format(len(values) - size) if len(values) > size else '')


def check_inputs(executions, prices, fx, currencies, fund_currency, dates, corporate=None, flows=None,
                 share_classes=None, raise_errors=False):
    """Check the inputs of :func:`fundshadow.portfolio.build_strategy` and :func:`fundshadow.fund.run_fund`.

    :param share_classes: the :class:`fundshadow.fund.ShareClass` objects, or their names
    :param raise_errors: raise a ValueError listing the errors, if any
    :return: DataFrame with ``level`` (``'error'``: the run fails or is wrong; ``'warning'``: to check), ``input``,
        ``message`` and ``fix``
    """
    issues = []
    dates = pd.DatetimeIndex(dates)
    if not dates.is_monotonic_increasing or dates.has_duplicates:
        _issue(issues, 'error', 'dates', 'the valuation dates are not sorted or not unique',
               'pass sorted unique dates, for instance fund.valuation_dates(...)')
    if fund_currency not in fx:
        _issue(issues, 'error', 'fx', 'the fund currency {} is not a column of fx'.format(fund_currency),
               'add a column {} (1 if fx is in the fund currency)'.format(fund_currency))
    if not _missing(executions, ['timestamp', 'asset', 'quantity', 'price'], 'executions', issues):
        stamps = pd.to_datetime(executions['timestamp'], errors='coerce')
        if stamps.isna().any():
            _issue(issues, 'error', 'executions', '{} timestamps cannot be read'.format(int(stamps.isna().sum())),
                   'give the timestamps as dates or ISO strings, without a time zone')
        if getattr(stamps.dt, 'tz', None) is not None:
            _issue(issues, 'error', 'executions', 'the timestamps have a time zone',
                   'convert them to the local time of the valuation, then drop the time zone (tz_localize(None))')
            stamps = stamps.dt.tz_localize(None)
        for column in ('quantity', 'price'):
            bad = pd.to_numeric(executions[column], errors='coerce').isna()
            if bad.any():
                _issue(issues, 'error', 'executions', '{} rows without a {}'.format(int(bad.sum()), column),
                       'fill or drop them')
        zero = executions['quantity'] == 0
        if zero.any():
            _issue(issues, 'warning', 'executions', '{} rows of quantity 0, ignored'.format(int(zero.sum())),
                   'drop them, or check that the quantity is not in another column')
        if len(dates):
            late = stamps > dates[-1]
            if late.any():
                _issue(issues, 'error', 'executions', '{} trades after the last valuation date'.format(
                    int(late.sum())), 'extend the valuation dates or drop the trades')
            midnight = (dates == dates.normalize()).all()
            timed = stamps.notna() & (stamps != stamps.dt.normalize()) & stamps.dt.normalize().isin(dates)
            if midnight and timed.any():
                _issue(issues, 'warning', 'executions',
                       '{} trades have a time on a valuation date at midnight: they count on the next valuation date'
                       .format(int(timed.sum())),
                       'normalize the timestamps (timestamp.dt.normalize()) or give the dates the time of the close')
        known = set(prices.columns) | set(fx.columns)
        unknown = sorted(set(executions['asset']) - known)
        if unknown:
            _issue(issues, 'error', 'executions', 'assets without prices: {}'.format(_sample(unknown)),
                   'add their close prices in local currency to prices')
        for asset, first in stamps.groupby(executions['asset']).min().items():
            if asset not in prices or pd.isna(first) or not len(dates) or first > dates[-1]:
                continue
            valued = dates[dates.searchsorted(first)]  # the valuation date the first trade belongs to
            valid = prices[asset].dropna()
            if valid.empty or valid.index[0] > valued:
                _issue(issues, 'error', 'prices', 'no price of {} at its first trade ({:%Y-%m-%d})'.format(
                    asset, first), 'add the prices from the first trade on')
        nonpositive = [a for a in prices.columns if (prices[a].dropna() <= 0).any()]
        if nonpositive:
            _issue(issues, 'warning', 'prices', 'prices at or below 0: {}'.format(_sample(nonpositive)),
                   'check them: only some derivatives (premiums of options) can be worth 0')
        traded = set(executions['asset']) - set(fx.columns)
        local = {asset: currencies.get(asset, fund_currency) for asset in traded}
        missing = sorted({c for c in local.values() if c not in fx})
        if 'settlement_currency' in executions:
            missing += sorted(set(executions['settlement_currency'].dropna()) - set(fx.columns) - set(missing))
        if missing:
            _issue(issues, 'error', 'fx', 'currencies without exchange rates: {}'.format(missing),
                   'add their rates to fx, as the value of one unit in a common numeraire')
        if executions.duplicated().any():
            _issue(issues, 'warning', 'executions', '{} duplicated rows'.format(int(executions.duplicated().sum())),
                   'check that they are distinct trades (two fills at the same price), or drop them')
    if fund_currency in fx and len(dates):
        rates = fx[fund_currency].reindex(fx.index.union(dates)).ffill().reindex(dates)
        if rates.isna().any():
            _issue(issues, 'error', 'fx', 'no rate of the fund currency before {:%Y-%m-%d}'.format(
                rates[rates.notna()].index[0] if rates.notna().any() else dates[-1]),
                   'start fx at or before the first valuation date')
    if corporate is not None and len(corporate):
        if not _missing(corporate, ['date', 'asset'], 'corporate', issues):
            legacy = [column for column in ('obtained', 'cash', 'spinoff_obtained') if column in corporate]
            if legacy:
                _issue(issues, 'error', 'corporate', 'columns no longer used: {}'.format(legacy),
                       'give what the holder receives per share held: shares, dividend, withheld, paid, '
                       'spinoff_asset, spinoff_shares')

            def column(name, default):
                return (pd.to_numeric(corporate[name], errors='coerce').fillna(default) if name in corporate
                        else pd.Series(default, index=corporate.index, dtype=float))
            shares, dividend = column('shares', 1.0), column('dividend', 0.0)
            withheld, paid, spun = column('withheld', 0.0), column('paid', 0.0), column('spinoff_shares', 0.0)
            ratio = (pd.to_numeric(corporate['ratio'], errors='coerce') if 'ratio' in corporate
                     else pd.Series(np.nan, index=corporate.index))
            if ((shares < 0) | (dividend < 0) | (withheld < 0) | (paid < 0) | (spun < 0)).any():
                _issue(issues, 'error', 'corporate', 'negative amounts',
                       'shares, dividend, withheld, paid and spinoff_shares are received per share held, at least 0')
            if (withheld > dividend).any():
                _issue(issues, 'error', 'corporate', 'tax withheld above the dividend',
                       'dividend is the gross amount per share, withheld the part kept by the tax authority')
            if (ratio <= 0).any():
                _issue(issues, 'error', 'corporate', 'ratios not positive',
                       'the ratio, optional, is the close before the event divided by the close after it')
            outside = ~pd.to_datetime(corporate['date']).between(dates[0], dates[-1]) if len(dates) else []
            if len(dates) and outside.any():
                _issue(issues, 'warning', 'corporate', '{} events outside the valuation dates, ignored'.format(
                    int(outside.sum())), 'drop them, or extend the dates')
            # the value received per share is the close before the event: the prices must show it
            inconsistent = []
            for k, event in enumerate(corporate.itertuples()):
                if event.asset not in prices:
                    continue
                series = prices[event.asset].dropna()
                day = pd.Timestamp(event.date)
                before, after = series[series.index < day], series[series.index >= day]
                if not (len(before) and len(after) and after.iloc[0] > 0):
                    continue
                implied = ratio.iat[k]
                if np.isnan(implied):
                    if spun.iat[k] > 0:
                        continue  # valued with the price of the new asset by build_strategy
                    implied = shares.iat[k] + (dividend.iat[k] - paid.iat[k]) / after.iloc[0]
                observed = before.iloc[-1] / after.iloc[0]
                if implied <= 0 or abs(np.log(observed / implied)) > np.log(1.25):
                    inconsistent.append('{} {:%Y-%m-%d} (implied ratio {:.3g}, prices {:.3g})'.format(
                        event.asset, day, implied, observed))
            if inconsistent:
                _issue(issues, 'warning', 'corporate', 'events far from the move of the prices: {}'.format(
                    _sample(inconsistent)),
                    'give unadjusted closes (a split halves the price on its ex-date), the ex-date as date, and '
                    'the amounts per share held')
    if flows is not None and len(flows):
        if not _missing(flows, ['timestamp', 'share_class', 'delta_shares'], 'flows', issues):
            names = None if share_classes is None else {getattr(c, 'name', c) for c in share_classes}
            if names is not None:
                unknown = sorted(set(flows['share_class']) - names)
                if unknown:
                    _issue(issues, 'error', 'flows', 'unknown share classes: {}'.format(unknown),
                           'use the names of the ShareClass objects')
            if pd.to_numeric(flows['delta_shares'], errors='coerce').isna().any():
                _issue(issues, 'error', 'flows', 'flows without a number of shares', 'fill or drop them')
            if len(dates) and (pd.to_datetime(flows['timestamp']) > dates[-1]).any():
                _issue(issues, 'error', 'flows', 'flows after the last valuation date', 'drop them')
            if len(dates) and not (pd.to_datetime(flows['timestamp']) <= dates[0]).any():
                _issue(issues, 'warning', 'flows', 'no flow at the first valuation date: the fund starts empty',
                       'give the launch subscriptions at the first date, or start from an inventory '
                       '(run_fund(opening=...))')
    table = pd.DataFrame(issues, columns=['level', 'input', 'message', 'fix'])
    errors = table[table['level'] == 'error']
    if raise_errors and len(errors):
        raise ValueError('Invalid inputs:\n' + '\n'.join('- {}: {} ({})'.format(*row[1:]) for row in
                                                         errors.itertuples(index=False)))
    return table


def reconcile(history, official, tolerance=1e-4):
    """Rebuilt NAV per share against the official NAV, date by date.

    :param history: result of :func:`fundshadow.fund.run_fund`
    :param official: official NAV per share in the class currency: a DataFrame (dates x share classes), or a Series
        for the only class
    :param tolerance: relative gap above which a date is flagged
    :return: DataFrame with ``date``, ``share_class``, ``rebuilt``, ``official``, ``gap``, ``relative``, ``jump``
        (change of the relative gap since the previous date: where an error enters) and ``beyond``
    """
    if isinstance(official, pd.Series):
        names = history.classes.index.get_level_values('share_class').unique()
        if len(names) != 1:
            raise ValueError('Several share classes: give the official NAV as a DataFrame by class')
        official = official.to_frame(names[0])
    frames = []
    for name in official.columns:
        rebuilt = history.share_class(name)['nav']
        given = official[name].dropna()
        common = rebuilt.index.intersection(given.index)
        frame = pd.DataFrame({'rebuilt': rebuilt[common], 'official': given[common]})
        frame['gap'] = frame['rebuilt'] - frame['official']
        frame['relative'] = frame['gap'] / frame['official']
        frame['jump'] = frame['relative'].diff().fillna(frame['relative'])
        frame['beyond'] = frame['relative'].abs() > tolerance
        frames.append(frame.assign(share_class=name).rename_axis('date').reset_index())
    columns = ['date', 'share_class', 'rebuilt', 'official', 'gap', 'relative', 'jump', 'beyond']
    return pd.concat(frames, ignore_index=True)[columns] if frames else pd.DataFrame(columns=columns)


def reconciliation_summary(table, tolerance=1e-4, top=5):
    """Summary of :func:`reconcile` by share class: the largest and the last relative gaps, the dates beyond the
    tolerance, and the dates where the gap jumps most, to investigate first.

    :return: DataFrame by share class
    """
    rows = {}
    for name, frame in table.groupby('share_class'):
        biggest = frame.reindex(frame['jump'].abs().sort_values(ascending=False).index).head(top)
        beyond = frame[frame['relative'].abs() > tolerance]
        rows[name] = {'dates': len(frame), 'max_relative': frame['relative'].abs().max(),
                      'last_relative': frame['relative'].iloc[-1], 'beyond': len(beyond),
                      'first_beyond': beyond['date'].iloc[0] if len(beyond) else pd.NaT,
                      'largest_jumps': [(d.date().isoformat(), float(j)) for d, j in zip(biggest['date'],
                                                                                          biggest['jump'])
                                        if abs(j) > tolerance / 10]}
    return pd.DataFrame.from_dict(rows, orient='index')
