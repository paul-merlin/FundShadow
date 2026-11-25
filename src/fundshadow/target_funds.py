"""Dealing terms of the target funds: when an order is dealt, when it is paid, and how much of it.

A target fund is not sold on a market: an order is dealt at a NAV date of the fund, if it reaches the fund before the
cut-off and the notice period set by its prospectus, and paid a number of business days after that NAV date. A
redemption can also be:

* **gated**: when the requests exceed a fraction of the fund (a fund-level gate) or of the holding of the investor
  (an investor-level gate), only that fraction is redeemed at the NAV date, and the rest is carried to the next NAV
  dates, or cancelled and to be sent again;
* **locked up**: not before the end of a period from the subscription (a hard lock-up), or only against a fee (a
  soft lock-up);
* **charged** a redemption fee, kept by the target fund;
* **suspended**: no NAV date during a suspension; the orders wait for its end;
* **side-pocketed**: a fraction of the target fund, its illiquid assets, is set apart; a redemption pays the rest at
  once, and the side pocket when it is sold, at a date often unknown.

:class:`FundTerms` holds these terms for one fund:

* ``frequency``: the NAV dates, a pandas frequency (``'B'`` every business day, ``'W-FRI'`` every Friday, ``'BME'``
  the last business day of the month, ``'BQE'`` of the quarter) or the list of the dates; a date that is a holiday
  moves to the business day before (``roll='preceding'``) or after (``'following'``);
* ``cutoff_days`` and ``cutoff``: the cut-off, ``cutoff_days`` business days before the NAV date at the time
  ``cutoff`` (from midnight): 0 and 12 hours for an order taken until noon on the NAV date, 1 and 12 hours for noon
  the business day before;
* ``subscription_notice``, ``redemption_notice``: the notice period before the cut-off, a ``pd.Timedelta``
  (calendar days) or a ``pd.offsets.BDay``;
* ``subscription_settlement``, ``redemption_settlement``: the settlement cycle in business days after the NAV date;
* ``gate`` (fraction redeemed at most per NAV date, None without gate), ``gate_level`` (``'fund'`` or
  ``'investor'``) and ``gate_carry`` (True: the rest is carried to the next NAV date; False: the order is cancelled
  and sent again, with its notice);
* ``lock_up`` (a period from the subscription, ``pd.DateOffset(years=1)`` for instance, None without lock-up) and
  ``lock_up_fee`` (None for a hard lock-up; the fee of a redemption during a soft one). The lock-up runs lot by lot,
  from the subscription of each lot (:func:`lots`), and a redemption takes the lots in the order ``lot_order``,
  ``'fifo'`` (the oldest first, the usual rule) or ``'lifo'``;
* ``redemption_fee``: the fraction of the amount redeemed kept by the target fund;
* ``suspensions``: the periods without NAV, pairs of dates ``(first day, last day)``;
* ``side_pocket`` (fraction of the target fund set apart) and ``side_pocket_release`` (date it is paid, None if
  unknown);
* ``holidays``: the days without NAV or settlement.

The executions of a target fund are dated at their NAV date: :func:`settlement_cycles` gives the cycles to pass to
:func:`fundshadow.custody.settlement_dates`, and a redemption fee paid is a cost of the execution (``costs``).
:func:`order_dates` gives the NAV date and the settlement date of an order sent now, :func:`redemption_schedule` the
redemptions of an order, and :func:`redemption_ladder` the cash a portfolio of target funds pays back, by date: the
liability side of a liquidity stress. To stress the terms themselves (a gate triggered, a suspension), change them
with ``dataclasses.replace``.
"""
import datetime
from dataclasses import dataclass

import numpy as np
import pandas as pd

SIDES = ('buy', 'sell')


@dataclass
class FundTerms:
    """Dealing terms of a target fund (see the module)."""
    frequency: object = 'B'
    cutoff: pd.Timedelta = pd.Timedelta(hours=12)
    cutoff_days: int = 0
    subscription_notice: object = pd.Timedelta(0)
    redemption_notice: object = pd.Timedelta(0)
    subscription_settlement: int = 2
    redemption_settlement: int = 3
    gate: float = None
    gate_level: str = 'fund'
    gate_carry: bool = True
    lock_up: object = None
    lock_up_fee: float = None
    lot_order: str = 'fifo'
    redemption_fee: float = 0.0
    suspensions: tuple = ()
    side_pocket: float = 0.0
    side_pocket_release: object = None
    holidays: tuple = ()
    roll: str = 'preceding'

    def __post_init__(self):
        if self.gate_level not in ('fund', 'investor'):
            raise ValueError("gate_level must be 'fund' or 'investor'")
        if self.lot_order not in ('fifo', 'lifo'):
            raise ValueError("lot_order must be 'fifo' or 'lifo'")
        if self.roll not in ('preceding', 'following'):
            raise ValueError("roll must be 'preceding' or 'following'")
        if self.gate is not None and not 0 < self.gate <= 1:
            raise ValueError('gate must be in (0, 1]')
        for name in ('redemption_fee', 'lock_up_fee', 'side_pocket'):
            value = getattr(self, name)
            if value is not None and not 0 <= value < 1:
                raise ValueError('{} must be in [0, 1)'.format(name))

    def _closed(self):
        return np.array(list(self.holidays), dtype='datetime64[D]')

    def notice(self, side):
        return self.subscription_notice if side == 'buy' else self.redemption_notice

    def deadline(self, nav_date, side):
        """Last time an order can reach the fund to be dealt at ``nav_date``."""
        day = np.datetime64(pd.Timestamp(nav_date).date(), 'D')
        day = np.busday_offset(day, -int(self.cutoff_days), roll='backward', holidays=self._closed())
        return pd.Timestamp(day) + self.cutoff - self.notice(side)

    def settlement(self, nav_date, side):
        """Settlement date of an order dealt at ``nav_date``."""
        days = self.subscription_settlement if side == 'buy' else self.redemption_settlement
        day = np.datetime64(pd.Timestamp(nav_date).date(), 'D')
        return pd.Timestamp(np.busday_offset(day, int(days), roll='forward', holidays=self._closed()))

    def lock_up_end(self, subscribed):
        """First day a subscription of ``subscribed`` can be redeemed without the lock-up (None without lock-up)."""
        if self.lock_up is None or subscribed is None:
            return None
        return pd.Timestamp(subscribed).normalize() + self.lock_up


def nav_dates(terms, start, end):
    """NAV dates of the fund from ``start`` to ``end``: holidays moved to a business day, suspensions removed."""
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end)
    if isinstance(terms.frequency, str):
        raw = pd.date_range(start, end, freq=terms.frequency)
    else:
        raw = pd.DatetimeIndex(pd.to_datetime(list(terms.frequency))).normalize()
        raw = raw[(raw >= start) & (raw <= end)]
    if raw.empty:
        return raw
    rolled = np.busday_offset(raw.to_numpy().astype('datetime64[D]'), 0,
                              roll='backward' if terms.roll == 'preceding' else 'forward', holidays=terms._closed())
    dates = pd.DatetimeIndex(np.unique(rolled))
    for first, last in terms.suspensions:
        dates = dates[(dates < pd.Timestamp(first)) | (dates > pd.Timestamp(last))]
    return dates


def _first(terms, time, accept):
    """First NAV date at or after the day of ``time`` that ``accept`` accepts, searching further and further."""
    time = pd.Timestamp(time)
    span = 400
    while span <= 40000:
        for day in nav_dates(terms, time - pd.Timedelta(days=7), time + pd.Timedelta(days=span)):
            if accept(day):
                return day
        span *= 10
    raise ValueError('No NAV date found after {}'.format(time))


def next_nav_date(terms, time, side, after=None):
    """NAV date at which an order sent at ``time`` is dealt, given the cut-off and the notice of ``side``.

    :param after: a day before which the order cannot be dealt (the end of a hard lock-up)
    """
    if side not in SIDES:
        raise ValueError("side must be 'buy' or 'sell'")
    time = pd.Timestamp(time)
    after = pd.Timestamp('1900-01-01') if after is None else pd.Timestamp(after)
    return _first(terms, max(time, after), lambda day: time <= terms.deadline(day, side) and day >= after)


def order_dates(terms, time, side, subscribed=None):
    """NAV date and settlement date of an order sent at ``time``: ``(nav_date, settlement_date)``.

    :param subscribed: date of the subscription of the shares redeemed, for the lock-up
    """
    after = terms.lock_up_end(subscribed) if side == 'sell' and terms.lock_up_fee is None else None
    nav_date = next_nav_date(terms, time, side, after)
    return nav_date, terms.settlement(nav_date, side)


def lots(executions, asset, time=None, order='fifo', opening=None, since=None):
    """Lots of a target fund held at ``time``: each subscription opens a lot, each redemption takes the lots in the
    order ``order`` (``'fifo'`` or ``'lifo'``).

    :param executions: executions with ``timestamp``, ``asset`` and ``quantity``
    :param opening: the lots held at an inventory, DataFrame with ``subscribed`` and ``quantity`` (from the register
        of the target fund), so that the lock-ups run from the subscriptions and not from the inventory
    :param since: with ``opening``, the date of the inventory: only the executions after it are counted
    :return: DataFrame with ``subscribed`` (date) and ``quantity``, oldest first
    """
    if order not in ('fifo', 'lifo'):
        raise ValueError("order must be 'fifo' or 'lifo'")
    held = [] if opening is None else [[pd.Timestamp(day).normalize(), float(quantity)] for day, quantity in
                                       zip(opening['subscribed'], opening['quantity'])]
    held.sort(key=lambda lot: lot[0])
    frame = executions[executions['asset'] == asset]
    stamps = pd.to_datetime(frame['timestamp'])
    keep = np.ones(len(frame), bool)
    if time is not None:
        keep &= (stamps <= pd.Timestamp(time)).to_numpy()
    if since is not None:
        keep &= (stamps > pd.Timestamp(since)).to_numpy()
    frame, stamps = frame[keep], stamps[keep]
    for position in np.argsort(stamps.to_numpy(), kind='stable'):
        day, quantity = stamps.iat[position], float(frame['quantity'].iat[position])
        if quantity > 0:
            held.append([day.normalize(), quantity])
            continue
        need = -quantity
        for lot in (held if order == 'fifo' else reversed(held)):
            take = min(lot[1], need)
            lot[1] -= take
            need -= take
            if need <= 0:
                break
        if need > 1e-9:
            raise ValueError('More shares of {} redeemed than held at {}'.format(asset, day))
        held = [lot for lot in held if lot[1] > 1e-12]
    return pd.DataFrame(held, columns=['subscribed', 'quantity'])


def _taken(terms, subscribed, quantity):
    """The lots an order of ``quantity`` shares redeems, in the order of the terms: ``[subscribed, shares]``."""
    if subscribed is None or isinstance(subscribed, (str, datetime.date, np.datetime64)):
        return [[None if subscribed is None else pd.Timestamp(subscribed).normalize(), quantity]]
    frame = pd.DataFrame(subscribed).sort_values('subscribed', kind='stable',
                                                 ascending=terms.lot_order == 'fifo')
    taken, need = [], quantity
    for day, shares in zip(frame['subscribed'], frame['quantity']):
        take = min(float(shares), need)
        if take > 0:
            taken.append([pd.Timestamp(day).normalize(), take])
        need -= take
    if need > 1e-9 * max(quantity, 1.0):
        raise ValueError('The lots hold fewer shares than the order')
    return taken


def redemption_schedule(terms, quantity, time, fund_shares=None, others=0.0, subscribed=None, max_dealings=200):
    """Redemptions of an order of ``quantity`` shares sent at ``time``, NAV date by NAV date and lot by lot.

    The order takes the lots in the order of the terms (``lot_order``). Under a hard lock-up, a lot waits for the end
    of its lock-up; under a soft one, it pays the fee of the lock-up until then.

    A fund-level gate lets out at most ``gate * fund_shares`` shares per NAV date, shared pro rata between the
    requests: those of the order and ``others * fund_shares`` shares asked by the other investors at every NAV date
    (0 by default: the order alone; 0.2 for a run of 20% of the fund at each date). An investor-level gate lets out
    at most ``gate * quantity`` shares of the order per NAV date. The shares let out are taken from the lots in their
    order. What is not redeemed is carried to the next NAV date, or sent again with its notice when ``gate_carry`` is
    False.

    Of the shares redeemed, the fraction ``side_pocket`` is paid at the release of the side pocket, the rest at the
    settlement date, less the redemption fee (or the fee of a soft lock-up, during the lock-up).

    :param fund_shares: shares of the target fund outstanding, held constant (needed with a fund-level gate)
    :param subscribed: the date of the subscription of the shares, or their lots (DataFrame with ``subscribed`` and
        ``quantity``, see :func:`lots`), for the lock-up
    :return: DataFrame with one row per NAV date and lot redeemed: ``nav_date``, ``subscribed`` (date of the lot,
        NaT if not given), ``requested`` (shares of the lot still to redeem), ``redeemed``, ``remaining``, ``fee``
        (rate), ``paid`` (shares paid at the settlement date, net of the fee), ``settlement_date``, ``side_pocket``
        (shares paid at the release) and ``release_date`` (NaT if unknown)
    """
    quantity = abs(float(quantity))
    if terms.gate is not None and terms.gate_level == 'fund' and fund_shares is None:
        raise ValueError('A fund-level gate needs the shares of the target fund (fund_shares)')
    hard = terms.lock_up is not None and terms.lock_up_fee is None
    release = pd.NaT if terms.side_pocket_release is None else pd.Timestamp(terms.side_pocket_release)
    taken = [[day, shares, terms.lock_up_end(day)] for day, shares in _taken(terms, subscribed, quantity)]
    rows, dealings = [], 0
    tiny = 1e-12 * max(quantity, 1.0)
    nav_date = next_nav_date(terms, time, 'sell')
    while any(lot[1] > tiny for lot in taken) and dealings < max_dealings:
        eligible = [lot for lot in taken if lot[1] > tiny and not (hard and lot[2] is not None and nav_date < lot[2])]
        if not eligible:  # every lot left is locked up: the first NAV date after the first end of a lock-up
            first, after = min(lot[2] for lot in taken if lot[1] > tiny), nav_date
            nav_date = _first(terms, max(first, after), lambda day: day >= first and day >= after)
            continue
        requested = sum(lot[1] for lot in eligible)
        if terms.gate is None:
            let_out = requested
        elif terms.gate_level == 'investor':
            let_out = min(requested, terms.gate * quantity)
        else:
            let_out = requested * min(1.0, terms.gate * fund_shares / (requested + others * fund_shares))
        settlement = terms.settlement(nav_date, 'sell')
        for lot in eligible:
            redeemed = min(lot[1], let_out)
            if redeemed <= tiny:
                break
            let_out -= redeemed
            locked = lot[2] is not None and nav_date < lot[2]
            fee = terms.lock_up_fee if locked else terms.redemption_fee
            liquid = redeemed * (1.0 - terms.side_pocket)
            rows.append((nav_date, lot[0], lot[1], redeemed, lot[1] - redeemed, fee, liquid * (1.0 - fee),
                         settlement, redeemed * terms.side_pocket, release))
            lot[1] -= redeemed
        dealings += 1
        last = nav_date
        if terms.gate_carry:
            nav_date = _first(terms, last + pd.Timedelta(days=1), lambda day: day > last)
        else:  # sent again just after the cut-off of the NAV date, with its notice
            nav_date = next_nav_date(terms, terms.deadline(last, 'sell') + terms.redemption_notice
                                     + pd.Timedelta(seconds=1), 'sell')
    schedule = pd.DataFrame(rows, columns=['nav_date', 'subscribed', 'requested', 'redeemed', 'remaining', 'fee',
                                           'paid', 'settlement_date', 'side_pocket', 'release_date'])
    schedule['subscribed'] = pd.to_datetime(schedule['subscribed'])
    return schedule


def redemption_ladder(positions, prices, terms, time, fund_shares=None, others=0.0, subscribed=None):
    """Cash paid back by the target funds if all of them are redeemed at ``time``, by date of payment.

    :param positions: shares held by asset (Series); only the assets of ``terms`` are redeemed
    :param prices: last NAV by asset, in the fund currency (Series): the cash is valued at that NAV
    :param terms: mapping from asset to its :class:`FundTerms`
    :param fund_shares: mapping from asset to the shares of the target fund outstanding
    :param others: fraction of each target fund redeemed by the other investors at every NAV date, one number or a
        mapping by asset
    :param subscribed: mapping from asset to the date of its subscription or to its lots (:func:`lots`), for the
        lock-ups
    :return: DataFrame indexed by date of payment, one column per target fund, net of the fees; the side pockets
        whose release date is unknown are on the row NaT, last
    """
    columns = {}
    for asset, fund in terms.items():
        held = float(positions.get(asset, 0.0))
        if held <= 0:
            continue
        share = others.get(asset, 0.0) if isinstance(others, dict) else others
        schedule = redemption_schedule(fund, held, time, (fund_shares or {}).get(asset), share,
                                       (subscribed or {}).get(asset))
        payments = pd.concat([schedule.set_index('settlement_date')['paid'],
                              schedule.set_index('release_date')['side_pocket']])
        payments = payments[payments != 0]
        columns[asset] = payments.groupby(level=0, dropna=False).sum() * float(prices[asset])
    ladder = pd.DataFrame(columns).fillna(0.0)
    ladder = ladder.sort_index(na_position='last')
    ladder.index.name = 'payment_date'
    return ladder


def settlement_cycles(terms):
    """Settlement cycles of the target funds, by asset, for :func:`fundshadow.custody.settlement_dates`: add them to
    the cycles of the markets, ``{**SETTLEMENT_CYCLES, **settlement_cycles(terms)}``."""
    return {asset: {'buy': fund.subscription_settlement, 'sell': fund.redemption_settlement}
            for asset, fund in terms.items()}
