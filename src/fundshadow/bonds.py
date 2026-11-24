"""Bonds, fixed or floating rate: prices with accrued interest, orders in yield, coupons and redemption.

Requires QuantLib (``pip install fundshadow[pricing]``), used for the schedules, calendars, day counts and the
conversion between yield and price.

A bond is an asset whose unit is one unit of nominal, valued at its dirty price per unit of nominal (clean price plus
accrued interest, divided by 100). Its PnL is then the PnL of any other asset, and its holding PnL includes the carry.
The coupons and the redemption are booked as corporate actions (:mod:`fundshadow.portfolio`):

* a coupon is a cash distribution at its ex-date: the dirty price drops by the coupon, the position is unchanged and
  the coupon is received in cash;
* the redemption, with the last coupon, sells the whole position at its redemption value.

A coupon belongs to the holders of the trades settled before its payment date: its ex-date is the first valuation
date whose settlement date is on or after the payment date. The accrued interest of the valuation is computed at that
settlement date (``accrual='settlement'``, the market convention: the execution PnL of a trade is then the gap between
its clean price and the close), or at the valuation date itself (``accrual='valuation'``, the accounting of a fund),
less the coupon between its ex-date and its payment date. Orders are always settled with the accrued interest at their
settlement date.

Inputs
------
``prices``: clean prices in percent of the nominal (99.5), as quoted, in the column of each bond.
``executions``: as for :func:`fundshadow.portfolio.build_strategy`, the quantity being a nominal amount, with either a
``price`` (clean price in percent) or a ``yield`` (yield to maturity, 0.031 for 3.1%, compounded at the coupon
frequency with the day count of the bond).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

DAY_COUNTS = ('ACT/ACT ICMA', '30/360', '30E/360', 'ACT/360', 'ACT/365F')


def _ql():
    try:
        import QuantLib
    except ImportError as error:  # pragma: no cover
        raise ImportError('Bonds need QuantLib: pip install fundshadow[pricing]') from error
    return QuantLib


def _date(ql, timestamp):
    timestamp = pd.Timestamp(timestamp)
    return ql.Date(timestamp.day, timestamp.month, timestamp.year)


def _timestamp(date):
    return pd.Timestamp(date.year(), date.month(), date.dayOfMonth())


def _calendar(ql, name):
    return {'TARGET': ql.TARGET(), 'UnitedKingdom': ql.UnitedKingdom(),
            'UnitedStates': ql.UnitedStates(ql.UnitedStates.GovernmentBond)}[name]


def _day_count(ql, name):
    return {'ACT/ACT ICMA': ql.ActualActual(ql.ActualActual.ISMA), '30/360': ql.Thirty360(ql.Thirty360.BondBasis),
            '30E/360': ql.Thirty360(ql.Thirty360.European), 'ACT/360': ql.Actual360(),
            'ACT/365F': ql.Actual365Fixed()}[name]


def _frequency(ql, frequency):
    return {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}[frequency]


ADJUSTMENTS = ('unadjusted', 'following', 'modified_following')


def _schedule(ql, bond):
    convention = {'unadjusted': ql.Unadjusted, 'following': ql.Following,
                  'modified_following': ql.ModifiedFollowing}[bond.adjustment]
    return ql.Schedule(_date(ql, bond.issue_date), _date(ql, bond.maturity), ql.Period(_frequency(ql, bond.frequency)),
                       _calendar(ql, bond.calendar), convention, convention, ql.DateGeneration.Backward, False)


def _check(bond):
    if bond.day_count not in DAY_COUNTS:
        raise ValueError('day_count must be one of {}'.format(DAY_COUNTS))
    if bond.adjustment not in ADJUSTMENTS:
        raise ValueError('adjustment must be one of {}'.format(ADJUSTMENTS))


@dataclass
class FixedRateBond:
    """Static data of a fixed-rate bullet bond.

    :param asset: identifier of the bond, its column in the prices
    :param coupon: annual coupon rate (0.04 for 4%)
    :param frequency: coupons per year (1, 2, 4 or 12)
    :param day_count: one of ``DAY_COUNTS``
    :param calendar: QuantLib calendar of the payments ('TARGET', 'UnitedKingdom', 'UnitedStates')
    :param settlement_days: settlement lag of a trade, in business days of the calendar
    :param adjustment: adjustment of the period ends to business days, 'unadjusted' for bonds (the coupon accrues
        to the theoretical date, paid the following business day), 'modified_following' for the legs of a swap
    """
    asset: str
    issue_date: pd.Timestamp
    maturity: pd.Timestamp
    coupon: float
    frequency: int = 1
    day_count: str = 'ACT/ACT ICMA'
    calendar: str = 'TARGET'
    settlement_days: int = 2
    redemption: float = 100.0
    adjustment: str = 'unadjusted'

    def __post_init__(self):
        _check(self)
        self.issue_date, self.maturity = pd.Timestamp(self.issue_date), pd.Timestamp(self.maturity)

    def quantlib(self):
        """The QuantLib bond (nominal 100) and its day count."""
        if getattr(self, '_quantlib', None) is None:
            self._quantlib = self._build()
        return self._quantlib

    def _build(self):
        ql = _ql()
        day_count = _day_count(ql, self.day_count)
        bond = ql.FixedRateBond(self.settlement_days, 100.0, _schedule(ql, self), [self.coupon], day_count,
                                ql.Following, self.redemption, _date(ql, self.issue_date))
        return bond, day_count

    def settlement_date(self, date):
        bond, _ = self.quantlib()
        return _timestamp(bond.settlementDate(_date(_ql(), date)))

    def accrued(self, dates):
        """Accrued interest in percent of the nominal at each date (taken as a settlement date)."""
        ql = _ql()
        bond, _ = self.quantlib()
        return np.array([bond.accruedAmount(_date(ql, date)) for date in dates])

    def clean_price(self, yield_, trade_date):
        """Clean price in percent of a trade done in yield at ``trade_date``."""
        ql = _ql()
        bond, day_count = self.quantlib()
        settlement = bond.settlementDate(_date(ql, trade_date))
        return bond.cleanPrice(yield_, day_count, ql.Compounded, _frequency(ql, self.frequency), settlement)

    def cashflows(self):
        """Payment dates and amounts in percent of the nominal: coupons, the last one including the redemption."""
        bond, _ = self.quantlib()
        flows = pd.Series([flow.amount() for flow in bond.cashflows()],
                          index=[_timestamp(flow.date()) for flow in bond.cashflows()])
        return flows.groupby(level=0).sum()


@dataclass
class FloatingRateBond:
    """Static data of a floating-rate bullet bond (FRN), whose coupons are computed from the history of its index.

    :param asset: identifier of the bond, its column in the prices
    :param spread: margin over the index (0.005 for 50 bp), the quoted margin of the prospectus
    :param fixings: history of the index, decimal rates (0.031 for 3.1%) indexed by date
    :param rate: 'term' for a term rate fixed before each period (Euribor 3 months: the fixing ``fixing_days``
        business days before the start of the period), 'compounded' for an overnight rate compounded over the period
        (ESTR, SOFR, SONIA), each day taking the fixing ``lookback`` business days before (lag without observation
        shift)
    :param index_floor: floor on the index (0.0 for the usual zero floor), None for none
    :param frequency: coupons per year; ``day_count``, ``calendar``, ``settlement_days`` and ``adjustment`` as for
        :class:`FixedRateBond`

    Before 2022, the euro overnight index was Eonia: give its history in ``fixings`` (Eonia equals ESTR + 8.5 bp
    from October 2019).
    """
    asset: str
    issue_date: pd.Timestamp
    maturity: pd.Timestamp
    spread: float
    fixings: pd.Series
    rate: str = 'term'
    frequency: int = 4
    day_count: str = 'ACT/360'
    calendar: str = 'TARGET'
    settlement_days: int = 2
    fixing_days: int = 2
    lookback: int = 5
    index_floor: float = None
    redemption: float = 100.0
    adjustment: str = 'unadjusted'

    def __post_init__(self):
        _check(self)
        if self.rate not in ('term', 'compounded'):
            raise ValueError("rate must be 'term' or 'compounded'")
        self.issue_date, self.maturity = pd.Timestamp(self.issue_date), pd.Timestamp(self.maturity)
        self.fixings = self.fixings.sort_index()
        ql = _ql()
        self._calendar = _calendar(ql, self.calendar)
        self._day_count = _day_count(ql, self.day_count)
        dates = [_timestamp(date) for date in _schedule(ql, self)]
        self.periods = list(zip(dates[:-1], dates[1:]))
        self.payments = [_timestamp(self._calendar.adjust(_date(ql, end), ql.Following)) for _, end in self.periods]

    def _advance(self, date, days):
        ql = _ql()
        return _timestamp(self._calendar.advance(_date(ql, date), days, ql.Days))

    def _fixing(self, date):
        if date > self.fixings.index[-1]:
            raise ValueError('No fixing of the index of {} on {:%Y-%m-%d}'.format(self.asset, date))
        value = self.fixings.asof(date)
        if np.isnan(value):
            raise ValueError('No fixing of the index of {} before {:%Y-%m-%d}'.format(self.asset, date))
        return value if self.index_floor is None else max(value, self.index_floor)

    def _year_fraction(self, start, end):
        return self._day_count.yearFraction(_date(_ql(), start), _date(_ql(), end))

    def _interest(self, start, end, date):
        """Interest in percent of the nominal from ``start`` to ``date`` within the period ``[start, end)``."""
        if date <= start:
            return 0.0
        if self.rate == 'term':
            index = self._fixing(self._advance(start, -self.fixing_days))
            return 100.0 * (index + self.spread) * self._year_fraction(start, date)
        ql = _ql()
        last = _date(ql, end - pd.Timedelta(days=1))
        days = [_timestamp(day) for day in self._calendar.businessDayList(_date(ql, start), last)]
        growth = 1.0
        for k, day in enumerate(days):
            if day >= date:
                break
            following = min(days[k + 1] if k + 1 < len(days) else end, date)
            growth *= 1.0 + self._fixing(self._advance(day, -self.lookback)) * self._year_fraction(day, following)
        return 100.0 * (growth - 1.0 + self.spread * self._year_fraction(start, date))

    def settlement_date(self, date):
        return self._advance(pd.Timestamp(date), self.settlement_days)

    def accrued(self, dates):
        """Accrued interest in percent of the nominal at each date (taken as a settlement date)."""
        accrued = []
        for date in pd.DatetimeIndex(dates):
            period = next(((start, end) for start, end in self.periods if start <= date < end), None)
            accrued.append(self._interest(*period, date) if period else 0.0)
        return np.array(accrued)

    def clean_price(self, yield_, trade_date):
        raise NotImplementedError('Orders on floating-rate bonds are given in price, not in yield')

    def cashflows(self):
        """Payment dates and amounts in percent of the nominal: coupons, the last one including the redemption.
        Coupons whose fixings are not known yet are NaN."""
        amounts = []
        for start, end in self.periods:
            try:
                amounts.append(self._interest(start, end, end))
            except ValueError:
                amounts.append(np.nan)
        amounts[-1] += self.redemption
        return pd.Series(amounts, index=self.payments)


def _accrued(bond, dates, accrual):
    """Accrued interest in percent at the valuation dates, and their settlement dates."""
    settlement = pd.DatetimeIndex([bond.settlement_date(date) for date in dates])
    if accrual == 'settlement':
        return bond.accrued(settlement), settlement
    if accrual != 'valuation':
        raise ValueError("accrual must be 'settlement' or 'valuation'")
    accrued = bond.accrued(dates)
    flows = bond.cashflows()
    for payment, amount in flows.iloc[:-1].items():
        # between the ex-date and the payment, the coupon is no longer the holder's
        accrued[(dates < payment) & (settlement >= payment)] -= amount
    return accrued, settlement


def dirty_prices(bonds, clean, dates, accrual='settlement'):
    """Dirty prices per unit of nominal of the bonds at the valuation dates.

    :param clean: clean prices in percent, one column per bond (other columns are ignored)
    :return: DataFrame indexed by ``dates``. From the redemption on, the price is the redemption value with the last
        coupon, at which the position is redeemed.
    """
    dates = pd.DatetimeIndex(dates)
    columns = {}
    for bond in bonds:
        series = clean[bond.asset].dropna()
        series = series.reindex(series.index.union(dates)).ffill().reindex(dates)
        accrued, settlement = _accrued(bond, dates, accrual)
        dirty = (series.to_numpy() + accrued) / 100.0
        flows = bond.cashflows()
        redeemed = np.asarray(settlement >= flows.index[-1])
        dirty[redeemed] = flows.iloc[-1] / 100.0
        columns[bond.asset] = dirty
    return pd.DataFrame(columns, index=dates)


def bond_events(bonds, dates, dirty):
    """Coupons and redemptions as corporate actions at their ex-dates (see
    :func:`fundshadow.portfolio.build_strategy`).

    :param dirty: dirty prices of :func:`dirty_prices`
    """
    dates = pd.DatetimeIndex(dates)
    rows = []
    for bond in bonds:
        reference = pd.DatetimeIndex([bond.settlement_date(date) for date in dates])
        flows = bond.cashflows()
        for k, (payment, amount) in enumerate(flows.items()):
            j = reference.searchsorted(payment, side='left')
            if j == 0 or j == len(dates):
                continue  # paid before the first valuation date, or after the last one
            if np.isnan(amount):
                raise ValueError('The coupon of {} paid on {:%Y-%m-%d} needs fixings of its index'.format(
                    bond.asset, payment))
            close = dirty[bond.asset].iat[j]
            if k == len(flows) - 1:
                # the position is sold at its redemption value, the close of that date
                rows.append({'date': dates[j], 'asset': bond.asset, 'ratio': 1.0, 'obtained': 0.0, 'cash': 2.0})
            else:
                ratio = 1.0 + amount / 100.0 / close
                rows.append({'date': dates[j], 'asset': bond.asset, 'ratio': ratio, 'obtained': 1.0, 'cash': ratio})
    return pd.DataFrame(rows, columns=['date', 'asset', 'ratio', 'obtained', 'cash'])


def bond_executions(bonds, executions):
    """Executions of the bonds at their dirty price per unit of nominal, from a clean price or a yield.

    Rows of other assets are returned unchanged. The ``yield`` column is dropped.
    """
    executions = executions.copy()
    by_asset = {bond.asset: bond for bond in bonds}
    has_yield = 'yield' in executions
    for row in executions.index[executions['asset'].isin(list(by_asset))]:
        bond = by_asset[executions.at[row, 'asset']]
        trade_date = pd.Timestamp(executions.at[row, 'timestamp'])
        if has_yield and pd.notna(executions.at[row, 'yield']):
            clean = bond.clean_price(executions.at[row, 'yield'], trade_date)
        else:
            clean = executions.at[row, 'price']
        accrued = bond.accrued([bond.settlement_date(trade_date)])[0]
        executions.at[row, 'price'] = (clean + accrued) / 100.0
    return executions.drop(columns='yield') if has_yield else executions


def prepare_bonds(bonds, executions, prices, dates, corporate=None, accrual='settlement'):
    """Executions, prices and corporate actions ready for :func:`fundshadow.portfolio.build_strategy`.

    The bonds' columns of ``prices`` (clean, in percent) are replaced by their dirty prices per unit of nominal, the
    executions of the bonds are priced the same way, and their coupons and redemptions are added to ``corporate``.
    """
    dirty = dirty_prices(bonds, prices, dates, accrual)
    prices = prices.drop(columns=[bond.asset for bond in bonds]).join(dirty, how='outer')
    events = bond_events(bonds, dates, dirty)
    corporate = events if corporate is None or len(corporate) == 0 else pd.concat([corporate, events],
                                                                                   ignore_index=True)
    return bond_executions(bonds, executions), prices, corporate
