"""Liquidity of the assets: how many days to sell each position, and the cash the portfolio frees, day by day.

A position is sold at most a fraction ``participation`` of its average daily volume (ADV) a day, so that the sale
does not move the price too much: ``days = |quantity| / (participation x ADV)``. The volume is an input, not fetched:

* the **addressable** volume is the right one: the order book of the main market and of the other lit venues
  (MTFs), the auctions (the closing auction included) and the dark pools. The volume of the main market alone
  understates the liquidity of a European share, often by half; the volume with every trade reported OTC or by
  systematic internalisers overstates it, part of them being out of reach of a manager (technical trades, trades
  within a group, trades reported twice);
* in a stress, the volumes may rise but the cost of trading rises more, and the dark liquidity goes first: ``stress``
  scales the volume down (0.5 for half the volume);
* the fund's own executions show how much of the volume it actually took (:func:`observed_participation`): a
  participation observed rather than assumed, and the execution PnL of the attribution gives its cost.

:func:`liquidation_schedule` sells the positions business day by business day, either each one as fast as it can
(``'fastest'``) or all of them in the same proportion every day, which keeps the composition of the portfolio
(``'pro_rata'``, limited by the slowest asset). :func:`liquidity_profile` sorts the cash into the buckets of days of
the reporting of alternative funds (AIFMD Annex IV). The cash paid back by the target funds
(:func:`fundshadow.target_funds.redemption_ladder`) adds to the schedule with :func:`combine`.

Cash, derivatives and bonds without a volume are not covered: the assets without an ADV are left out of the
schedule, and :func:`liquidation_days` gives them NaN.
"""
import numpy as np
import pandas as pd

#: Upper bounds of the buckets of days of the AIFMD reporting (Annex IV): 1 day or less, 2-7, 8-30, 31-90, 91-180,
#: 181-365, more than 365 days.
BUCKETS = (1, 7, 30, 90, 180, 365)
METHODS = ('fastest', 'pro_rata')


def _aligned(value, index):
    if np.isscalar(value):
        return pd.Series(float(value), index=index)
    return value.reindex(index).astype(float)


def _capacity(positions, adv, participation, stress):
    """Shares that can be sold a day, by asset (NaN without a volume)."""
    index = positions.index
    capacity = _aligned(adv, index) * _aligned(participation, index) * _aligned(stress, index)
    return capacity.where(capacity > 0)


def liquidation_days(positions, adv, participation=0.2, stress=1.0):
    """Business days needed to sell each position: ``|quantity| / (participation x ADV x stress)``.

    :param positions: quantity by asset (Series)
    :param adv: average daily volume by asset, in shares (Series)
    :param participation: fraction of the volume the fund can take a day, one number or by asset
    :param stress: factor on the volume, one number or by asset
    :return: Series by asset, NaN for the assets without a volume
    """
    return positions.abs().astype(float) / _capacity(positions, adv, participation, stress)


def liquidation_schedule(positions, prices, adv, date, participation=0.2, stress=1.0, method='fastest', costs=0.0,
                         holidays=None, max_days=1000):
    """Cash freed by selling the positions from the business day after ``date``, day by day.

    :param prices: price by asset in the fund currency (Series)
    :param method: ``'fastest'``, each position sold at its own pace, or ``'pro_rata'``, every position sold in the
        same proportion every day
    :param costs: cost of a sale as a fraction of its value (half the bid-ask spread and the impact), one number or
        by asset
    :param holidays: days without trading
    :param max_days: business days followed; what is left after them is on the row NaT, last
    :return: DataFrame indexed by date of the sale, one column per asset with a volume, cash in the fund currency
        (negative to buy back a short position)
    """
    if method not in METHODS:
        raise ValueError('method must be one of {}'.format(METHODS))
    positions = positions[positions != 0].astype(float)
    capacity = _capacity(positions, adv, participation, stress).dropna()
    held = positions[capacity.index].abs()
    if held.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([], name='date'))
    if method == 'pro_rata':
        capacity = held * (capacity / held).min()
    days = int(min(np.ceil((held / capacity).max() - 1e-12), max_days))
    steps = np.arange(1, days + 1)[:, None]
    done = np.minimum(held.to_numpy()[None, :], steps * capacity.to_numpy()[None, :])
    sold = np.diff(np.vstack([np.zeros((1, len(held))), done]), axis=0)
    start = np.datetime64(pd.Timestamp(date).date(), 'D')
    closed = np.array(list(holidays or []), dtype='datetime64[D]')
    index = pd.DatetimeIndex(np.busday_offset(start, steps[:, 0], roll='forward', holidays=closed))
    left = held.to_numpy() - done[-1]
    if (left > 1e-9 * held.to_numpy()).any():
        sold = np.vstack([sold, left])
        index = index.append(pd.DatetimeIndex([pd.NaT]))
    value = (np.sign(positions[held.index]) * prices.reindex(held.index).astype(float)
             * (1.0 - _aligned(costs, held.index))).to_numpy()
    schedule = pd.DataFrame(sold * value[None, :], index=index, columns=held.index)
    schedule.index.name = 'date'
    return schedule


def combine(*schedules):
    """Sum of schedules and ladders indexed by date (NaT, a date unknown, last), one column per asset."""
    frame = pd.concat(schedules, axis=1).fillna(0.0)
    frame = frame.T.groupby(level=0).sum().T
    frame = frame.groupby(level=0, dropna=False).sum()
    return frame.sort_index(na_position='last')


def liquidity_profile(schedule, date, total=None, buckets=BUCKETS):
    """Cash of a schedule by bucket of calendar days after ``date``.

    :param total: the value the shares are taken of, the NAV for instance; the total of the schedule by default
    :return: DataFrame indexed by bucket (``'1'``, ``'2-7'``, ..., ``'>365'``, and ``'unknown'`` for the dates
        unknown), with ``value``, ``share`` and ``cumulative`` (shares of ``total``)
    """
    date = pd.Timestamp(date).normalize()
    by_date = schedule.sum(axis=1)
    labels, lower = [], 0
    for upper in buckets:
        labels.append(str(upper) if lower + 1 == upper else '{}-{}'.format(lower + 1, upper))
        lower = upper
    labels.append('>{}'.format(buckets[-1]))
    elapsed = np.array([(day - date).days if pd.notna(day) else -1 for day in by_date.index])
    position = np.searchsorted(np.asarray(buckets), elapsed, side='left')
    keys = np.where(elapsed < 0, len(labels), position)
    value = pd.Series(by_date.to_numpy(), index=keys).groupby(level=0).sum()
    value = value.reindex(range(len(labels) + 1), fill_value=0.0)
    value.index = labels + ['unknown']
    total = float(by_date.sum()) if total is None else float(total)
    share = value / total
    return pd.DataFrame({'value': value, 'share': share, 'cumulative': share.cumsum()})


def observed_participation(executions, volumes):
    """Share of the market volume the fund took, by day and asset, from its executions.

    :param executions: executions with ``timestamp``, ``asset`` and ``quantity``
    :param volumes: market volume by day (dates x assets), on the same basis as the ADV
    :return: DataFrame with ``date``, ``asset``, ``traded`` (shares bought and sold), ``volume`` and
        ``participation``; its maximum or a high quantile by asset calibrates ``participation``
    """
    frame = pd.DataFrame({'date': pd.to_datetime(executions['timestamp']).dt.normalize(),
                          'asset': executions['asset'], 'traded': executions['quantity'].abs().astype(float)})
    traded = frame.groupby(['date', 'asset'], as_index=False)['traded'].sum()
    stacked = volumes.stack()
    stacked.index = stacked.index.set_names(['date', 'asset'])
    traded['volume'] = stacked.reindex(pd.MultiIndex.from_frame(traded[['date', 'asset']])).to_numpy(float)
    traded['participation'] = traded['traded'] / traded['volume'].where(traded['volume'] > 0)
    return traded
