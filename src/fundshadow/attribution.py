"""Transaction-based PnL of a strategy and its decomposition (Section 3 of the paper).

A strategy is a set of executions. Its PnL (Eq. 3) splits exactly into

* an execution PnL, each trade marked to the close of its valuation date, and
* a holding PnL, the PnL of the positions held from one close to the next (Proposition 2, Eq. 8).

Both are linear in the executions, so they add up over any partition of the strategy (Proposition 1) and over
sub-periods. The holding PnL further splits into the PnL of the average allocation held over the period (static)
and a timing PnL, ``sum_j (w_{j-1} - wbar) (P_j - P_{j-1})``, the covariance between positions and subsequent price
moves; the static and timing PnL are additive over a partition, not over sub-periods.

Conventions
-----------
* Every price and amount is expressed in the strategy (fund) currency.
* ``closes`` is a DataFrame indexed by the sorted, unique valuation dates, with one column per asset holding
  unadjusted close prices. Cash in the fund currency is not an asset: it funds the strategy.
* ``trades`` is a DataFrame with columns ``timestamp``, ``asset``, ``quantity`` (positive for a buy) and ``price``
  (net execution price, costs included). A trade belongs to the first valuation date at or after its timestamp and
  is marked to that close.
* ``ratios`` (optional) is a DataFrame shaped like ``closes`` holding corporate action ratios (price before / price
  after, for instance 2 for a two-for-one split). The ratio at date j multiplies the position carried from date
  j-1. Missing values mean 1.

Internally, quantities and prices are expressed in units of the first valuation date (``q / C`` and ``p * C`` with
``C`` the cumulative ratio): amounts are unchanged and prices become comparable through time.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

COMPONENTS = ['pnl_total', 'pnl_execution', 'pnl_holding', 'pnl_static', 'pnl_timing']


@dataclass
class Decomposition:
    """Result of :func:`decompose`.

    ``by_asset`` holds one row per asset with the PnL components (see ``COMPONENTS``) and, in current units, the
    average quantity held and the final quantity.
    ``residuals`` gives the largest absolute error of each accounting identity, it should be ~0.
    ``filled_prices`` counts the missing close prices that have been filled (bank holidays...).
    """
    by_asset: pd.DataFrame
    start: pd.Timestamp
    end: pd.Timestamp
    filled_prices: int = 0
    residuals: dict = field(default_factory=dict)

    @property
    def total(self):
        return self.by_asset[COMPONENTS].sum()


def _prepare(trades, closes, ratios):
    closes = closes.sort_index()
    if not closes.index.is_unique:
        raise ValueError('Valuation dates must be unique')
    trades = trades[trades['quantity'] != 0]
    unknown = set(trades['asset']) - set(closes.columns)
    if unknown:
        raise ValueError('No close price for assets {}'.format(sorted(unknown, key=str)))

    traded = set(trades['asset'])
    assets = [asset for asset in closes.columns if asset in traded]
    prices = closes[assets]
    no_price = [asset for asset in assets if prices[asset].isna().all()]
    if no_price:
        raise ValueError('No close price at all for assets {}'.format(no_price))
    filled_prices = int(prices.isna().sum().sum())
    # holidays take the last known close, a listing takes its first close (no position can exist before)
    prices = prices.ffill().bfill()

    dates = closes.index
    j = dates.searchsorted(pd.to_datetime(trades['timestamp']).to_numpy(), side='left')
    if (j == len(dates)).any():
        raise ValueError('Some trades happen after the last valuation date')

    ratio = np.ones((len(dates), len(assets)))
    if ratios is not None:
        ratio = ratios.reindex(index=dates, columns=assets).fillna(1.0).to_numpy(float, copy=True)
        ratio[0] = 1.0  # nothing is carried before the first valuation date
    cumulative_ratio = np.cumprod(ratio, axis=0)

    k = trades['asset'].map({asset: col for col, asset in enumerate(assets)}).to_numpy()
    return {
        'dates': dates, 'assets': assets, 'raw_prices': prices.to_numpy(float),
        'prices': prices.to_numpy(float) * cumulative_ratio, 'cumulative_ratio': cumulative_ratio,
        'j': j, 'k': k,
        'q': trades['quantity'].to_numpy(float) / cumulative_ratio[j, k],
        'p': trades['price'].to_numpy(float) * cumulative_ratio[j, k],
        'filled_prices': filled_prices}


def _date_index(dates, date):
    index = dates.get_indexer([pd.Timestamp(date)])[0]
    if index < 0:
        raise ValueError('{} is not a valuation date'.format(date))
    return index


def _paths(data, start, end, weights):
    """Positions, prices and trades over the window [start, end], in units of the first valuation date.

    Without ``start``, the window opens before the first valuation date: all the trades belong to the window.
    Otherwise, the window opens at the close of ``start``: the position held at that time is the initial position
    (bought at the close) and only the later trades belong to the window.
    """
    dates, j, k = data['dates'], data['j'], data['k']
    first = 0 if start is None else _date_index(dates, start)
    last = len(dates) - 1 if end is None else _date_index(dates, end)
    if last < first:
        raise ValueError('The end of the period is before its start')

    nb_asset = len(data['assets'])
    initial = np.zeros(nb_asset)
    in_window = j <= last
    if start is not None:
        np.add.at(initial, k[j <= first], data['q'][j <= first])
        in_window &= j > first

    tj, tk, tq, tp = j[in_window] - first, k[in_window], data['q'][in_window], data['p'][in_window]
    traded = np.zeros((last - first + 1, nb_asset))
    np.add.at(traded, (tj, tk), tq)
    positions = initial + np.cumsum(traded, axis=0)
    prices = data['prices'][first:last + 1]

    if weights == 'busdays':
        days = dates[first:last + 1].to_numpy().astype('datetime64[D]')
        period_weights = np.busday_count(days[:-1], days[1:]).astype(float)
    elif weights == 'periods':
        period_weights = np.ones(last - first)
    else:
        raise ValueError("weights must be 'busdays' or 'periods'")

    return {'first': first, 'last': last, 'initial': initial, 'positions': positions, 'prices': prices,
            'trade_row': tj, 'trade_col': tk, 'trade_q': tq, 'trade_p': tp, 'weights': period_weights}


def _average_quantity(held, period_weights, initial_position):
    if len(held) == 0:
        return initial_position
    if period_weights.sum() == 0:
        raise ValueError('Valuation dates of the period span no business day, use weights="periods"')
    return (held * period_weights[:, None]).sum(axis=0) / period_weights.sum()


def decompose(trades, closes, ratios=None, start=None, end=None, weights='busdays'):
    """Decompose the PnL of a strategy over a period, asset by asset.

    * ``pnl_total``: change of value of the holdings minus the net amount paid for the trades (Eq. 3).
    * ``pnl_execution``: trades marked to the close of their valuation date (Eq. 8).
    * ``pnl_holding``: PnL of the positions held from one close to the next, ``sum_j w_{j-1} (P_j - P_{j-1})``
      (Eq. 8). ``pnl_total = pnl_execution + pnl_holding``.
    * ``pnl_static``: PnL of the average position held over the period, ``wbar (P_end - P_start)``, where ``wbar``
      weights the position held over each period.
    * ``pnl_timing``: ``sum_j (w_{j-1} - wbar) (P_j - P_{j-1})``. ``pnl_holding = pnl_static + pnl_timing``.

    Without ``start``, the period starts from an empty strategy and includes the trades of the first valuation
    date. With ``start``, the positions held at the close of ``start`` are the initial positions.

    :param weights: 'busdays' weights each period by its number of business days, 'periods' gives the same weight
        to each valuation period (used by the static and timing PnL only).
    :rtype: Decomposition
    """
    data = _prepare(trades, closes, ratios)
    path = _paths(data, start, end, weights)
    positions, prices = path['positions'], path['prices']
    row, col, q, p = path['trade_row'], path['trade_col'], path['trade_q'], path['trade_p']
    nb_asset = len(data['assets'])

    def by_asset(values):
        result = np.zeros(nb_asset)
        np.add.at(result, col, values)
        return result

    close_at_trade = prices[row, col]
    held, price_moves = positions[:-1], np.diff(prices, axis=0)
    p_start, p_end = prices[0], prices[-1]

    execution = by_asset(q * (close_at_trade - p))
    holding = (held * price_moves).sum(axis=0)
    total = positions[-1] * p_end - path['initial'] * p_start - by_asset(q * p)
    average_quantity = _average_quantity(held, path['weights'], positions[0])
    static = average_quantity * (p_end - p_start)
    timing = ((held - average_quantity) * price_moves).sum(axis=0)

    ratio_end = data['cumulative_ratio'][path['last']]
    result = pd.DataFrame({
        'pnl_total': total, 'pnl_execution': execution, 'pnl_holding': holding, 'pnl_static': static,
        'pnl_timing': timing,
        'avg_quantity': average_quantity * ratio_end, 'quantity_end': positions[-1] * ratio_end,
        'price_start': data['raw_prices'][path['first']], 'price_end': data['raw_prices'][path['last']]},
        index=pd.Index(data['assets'], name='asset'))

    residuals = {
        'total = execution + holding': np.abs(total - execution - holding).max(initial=0.0),
        'holding = static + timing': np.abs(holding - static - timing).max(initial=0.0)}
    return Decomposition(by_asset=result, start=data['dates'][path['first']], end=data['dates'][path['last']],
                         filled_prices=data['filled_prices'], residuals=residuals)


def decompose_timeseries(trades, closes, ratios=None, start=None, end=None, weights='busdays'):
    """Strategy-level decomposition from ``start`` up to each valuation date of the period.

    Row t gives the components of :func:`decompose` with ``end=t`` (the average allocation, so the static PnL, is
    the one of the period [start, t]).

    :rtype: pandas.DataFrame
    """
    data = _prepare(trades, closes, ratios)
    path = _paths(data, start, end, weights)
    positions, prices = path['positions'], path['prices']
    row, col, q, p = path['trade_row'], path['trade_col'], path['trade_q'], path['trade_p']
    held, price_moves = positions[:-1], np.diff(prices, axis=0)
    nb_row, nb_asset = positions.shape

    execution = np.zeros((nb_row, nb_asset))
    np.add.at(execution, (row, col), q * (prices[row, col] - p))
    execution = np.cumsum(execution, axis=0)
    zeros = np.zeros((1, nb_asset))
    holding = np.vstack([zeros, np.cumsum(held * price_moves, axis=0)])

    elapsed = np.concatenate([[0.0], np.cumsum(path['weights'])])[:, None]
    weighted_held = np.vstack([zeros, np.cumsum(held * path['weights'][:, None], axis=0)])
    average_quantity = np.divide(weighted_held, elapsed, out=np.repeat(positions[:1], nb_row, axis=0),
                                 where=elapsed > 0)
    static = average_quantity * (prices - prices[0])

    dates = data['dates'][path['first']:path['last'] + 1]
    return pd.DataFrame({
        'pnl_total': (execution + holding).sum(axis=1), 'pnl_execution': execution.sum(axis=1),
        'pnl_holding': holding.sum(axis=1), 'pnl_static': static.sum(axis=1),
        'pnl_timing': (holding - static).sum(axis=1)}, index=dates)


def holdings(trades, closes, ratios=None):
    """End-of-day positions (after the trades of the day) at each valuation date, in current units.

    :rtype: pandas.DataFrame
    """
    data = _prepare(trades, closes, ratios)
    traded = np.zeros((len(data['dates']), len(data['assets'])))
    np.add.at(traded, (data['j'], data['k']), data['q'])
    return pd.DataFrame(np.cumsum(traded, axis=0) * data['cumulative_ratio'], index=data['dates'],
                        columns=data['assets'])


def holdings_at(trades, closes, timestamps, ratios=None):
    """Positions at any times, intraday included: the sum of the quantities traded up to each time (footnote of
    Eq. 1 of the paper), in current units.

    A time ``u`` of the valuation period ``(t_{j-1}, t_j]`` gets the position at the close of ``t_{j-1}``, rescaled
    by the corporate actions of ``t_j`` (a split takes effect at the opening of its ex-date), plus the trades of the
    period up to ``u`` included. At a valuation date, it is the position of :func:`holdings`.

    :param timestamps: a time or a list of times, none after the last valuation date
    :return: one row per time and one column per asset
    :rtype: pandas.DataFrame
    """
    data = _prepare(trades, closes, ratios)
    single = isinstance(timestamps, (str, pd.Timestamp)) or np.isscalar(timestamps)
    times = pd.DatetimeIndex(pd.to_datetime([timestamps] if single else list(timestamps)))
    periods = data['dates'].searchsorted(times, side='left')
    if (periods == len(data['dates'])).any():
        raise ValueError('Some times are after the last valuation date')
    traded = pd.to_datetime(trades.loc[trades['quantity'] != 0, 'timestamp']).to_numpy()
    positions = np.zeros((len(times), len(data['assets'])))
    for row, (period, time) in enumerate(zip(periods, times.to_numpy())):
        done = (data['j'] < period) | ((data['j'] == period) & (traded <= time))
        np.add.at(positions[row], data['k'][done], data['q'][done])
        positions[row] *= data['cumulative_ratio'][period]
    return pd.DataFrame(positions, index=times, columns=data['assets'])


def timing_test(trades, closes, ratios=None, start=None, end=None, weights='busdays', nb_draw=2000, seed=0):
    """Significance of the timing PnL against random timing.

    Under the null of no timing ability, positions are unrelated to future price moves. Price changes of all the
    assets are circularly shifted in time by a random number of periods, which preserves their autocorrelation and
    their cross-section, and the timing PnL is computed again with the actual positions.

    :return: the observed timing PnL, the simulated ones, and the one-sided p-values (share of draws below,
        respectively above, the observed value)
    :rtype: dict
    """
    data = _prepare(trades, closes, ratios)
    path = _paths(data, start, end, weights)
    held, price_moves = path['positions'][:-1], np.diff(path['prices'], axis=0)
    if len(held) < 2:
        raise ValueError('The period needs at least two valuation periods')
    average_quantity = _average_quantity(held, path['weights'], path['positions'][0])
    deviation = held - average_quantity

    observed = (deviation * price_moves).sum()
    shifts = np.random.default_rng(seed).integers(1, len(held), nb_draw)
    draws = np.array([(deviation * np.roll(price_moves, shift, axis=0)).sum() for shift in shifts])
    return {'observed': observed, 'draws': draws, 'p_lower': (draws <= observed).mean(),
            'p_upper': (draws >= observed).mean()}


def aggregate(decomposition, groups, default='Unclassified'):
    """Sum the asset components by group (sector, country...). ``groups`` maps an asset to its group."""
    by_asset = decomposition.by_asset[COMPONENTS]
    return by_asset.groupby(by_asset.index.map(lambda asset: groups.get(asset, default))).sum()
