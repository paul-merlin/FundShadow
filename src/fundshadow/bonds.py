"""Bonds, fixed rate, floating rate or inflation-linked: prices with accrued interest, orders in yield, coupons and
redemption; ex-coupon periods, amortizing and called bonds.

Requires QuantLib (``pip install fundshadow[pricing]``), used for the schedules, calendars, day counts and the
conversion between yield and price.

A bond is an asset whose unit is one unit of nominal, valued at its dirty price per unit of nominal (clean price plus
accrued interest, divided by 100). Its PnL is then the PnL of any other asset, and its holding PnL includes the carry.
The coupons and the redemption are booked as corporate actions (:mod:`fundshadow.portfolio`):

* a coupon is a cash distribution at its ex-date: the dirty price drops by the coupon, the position is unchanged and
  the coupon is received in cash;
* the redemption, with the last coupon, sells the whole position at its redemption value.

The unit is always one unit of the original nominal. Prices quoted on another basis are multiplied by the ``scale``
of the bond at settlement: the nominal outstanding of an amortizing bond, whose partial redemptions are cash
distributions like the coupons, or the index ratio of an inflation-linked bond, quoted in real terms. A bond called
by its issuer is redeemed at the call date, at the call price plus the interest accrued.

A coupon belongs to the holders of the trades settled before its payment date, or before its ex-coupon date for
bonds with an ex-coupon period (gilts): its ex-date is the first valuation date whose settlement date is on or after
that date. The accrued interest of the valuation is computed at that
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


def _with_call(coupons, principal, call, accrued, factor):
    """Flows per 100 of nominal of a bond called at ``call = (date, price)``: the coupons paid up to the call date,
    the principal repaid before it, then the call price and the interest accrued, on the nominal outstanding."""
    date, price = pd.Timestamp(call[0]), float(call[1])
    flows = pd.concat([coupons[coupons.index <= date], principal[principal.index < date]])
    final = pd.Series([factor * (price + accrued)], index=[date])
    return pd.concat([flows, final]).groupby(level=0).sum()


@dataclass
class FixedRateBond:
    """Static data of a fixed-rate bond: bullet, amortizing or called.

    :param asset: identifier of the bond, its column in the prices
    :param coupon: annual coupon rate (0.04 for 4%)
    :param frequency: coupons per year (1, 2, 4 or 12)
    :param day_count: one of ``DAY_COUNTS``
    :param calendar: QuantLib calendar of the payments ('TARGET', 'UnitedKingdom', 'UnitedStates')
    :param settlement_days: settlement lag of a trade, in business days of the calendar
    :param adjustment: adjustment of the period ends to business days, 'unadjusted' for bonds (the coupon accrues
        to the theoretical date, paid the following business day), 'modified_following' for the legs of a swap
    :param ex_coupon_days: business days before the payment from which the bond trades without its coupon (7 for
        gilts): a trade settled in that period does not receive it, and the accrued interest is then negative
    :param amortisation: nominal repaid at coupon dates before the maturity, in percent of the original nominal,
        as a mapping from date to amount ({'2026-06-15': 20.0}); the rest is repaid at the maturity. Prices and
        accrued interest are quoted on the nominal outstanding, quantities are original nominals
    :param call: ``(date, price)`` of a call exercised by the issuer: the bond is redeemed at that date at the price
        (percent of the nominal outstanding) plus the interest accrued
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
    ex_coupon_days: int = 0
    amortisation: dict = None
    call: tuple = None

    def __post_init__(self):
        _check(self)
        self.issue_date, self.maturity = pd.Timestamp(self.issue_date), pd.Timestamp(self.maturity)
        self.amortisation = ({pd.Timestamp(date): float(amount) for date, amount in self.amortisation.items()}
                             if self.amortisation else None)

    def quantlib(self):
        """The QuantLib bond (nominal 100) and its day count."""
        if getattr(self, '_quantlib', None) is None:
            self._quantlib = self._build()
        return self._quantlib

    def _build(self):
        ql = _ql()
        day_count = _day_count(ql, self.day_count)
        schedule = _schedule(ql, self)
        calendar = _calendar(ql, self.calendar)
        ex_coupon = ql.Period(self.ex_coupon_days, ql.Days) if self.ex_coupon_days else ql.Period()
        if self.amortisation:
            dates = [_timestamp(date) for date in schedule]
            unknown = set(self.amortisation) - set(dates[1:-1])
            if unknown:
                raise ValueError('Amortisation of {} at dates that are not coupon dates: {}'.format(
                    self.asset, sorted(unknown)))
            outstanding, notionals = 100.0, []
            for start in dates[:-1]:
                outstanding -= self.amortisation.get(start, 0.0)
                notionals.append(outstanding)
            bond = ql.AmortizingFixedRateBond(self.settlement_days, notionals, schedule, [self.coupon], day_count,
                                              ql.Following, _date(ql, self.issue_date), ex_coupon, calendar)
        else:
            bond = ql.FixedRateBond(self.settlement_days, 100.0, schedule, [self.coupon], day_count, ql.Following,
                                    self.redemption, _date(ql, self.issue_date), calendar, ex_coupon, calendar)
        return bond, day_count

    def settlement_date(self, date):
        bond, _ = self.quantlib()
        return _timestamp(bond.settlementDate(_date(_ql(), date)))

    def ex_date(self, payment):
        """First settlement date that no longer receives the flow paid at ``payment``."""
        if not self.ex_coupon_days:
            return pd.Timestamp(payment)
        ql = _ql()
        return _timestamp(_calendar(ql, self.calendar).advance(_date(ql, payment), -self.ex_coupon_days, ql.Days))

    def scale(self, dates):
        """Nominal outstanding per unit of original nominal at each date (taken as a settlement date): the prices
        quoted on the nominal outstanding are multiplied by it."""
        dates = pd.DatetimeIndex(dates)
        factor = np.ones(len(dates))
        if self.amortisation:
            _, principal = self._flows()
            for payment, amount in principal.iloc[:-1].items():
                factor[dates >= self.ex_date(payment)] -= amount / 100.0
        return factor

    def accrued(self, dates):
        """Accrued interest in percent of the nominal outstanding at each date (taken as a settlement date)."""
        ql = _ql()
        bond, _ = self.quantlib()
        return np.array([bond.accruedAmount(_date(ql, date)) for date in dates])

    def clean_price(self, yield_, trade_date):
        """Clean price in percent of a trade done in yield at ``trade_date``."""
        ql = _ql()
        bond, day_count = self.quantlib()
        settlement = bond.settlementDate(_date(ql, trade_date))
        return bond.cleanPrice(yield_, day_count, ql.Compounded, _frequency(ql, self.frequency), settlement)

    def _flows(self):
        """Coupons and principal repaid per 100 of original nominal, by payment date."""
        ql = _ql()
        bond, _ = self.quantlib()
        coupons, principal = {}, {}
        for flow in bond.cashflows():
            target = coupons if ql.as_coupon(flow) is not None else principal
            date = _timestamp(flow.date())
            target[date] = target.get(date, 0.0) + flow.amount()
        return pd.Series(coupons, dtype=float), pd.Series(principal, dtype=float)

    def cashflows(self):
        """Payment dates and amounts in percent of the original nominal: coupons and principal repaid, the last one
        including the final redemption."""
        coupons, principal = self._flows()
        if self.call is not None:
            date = pd.Timestamp(self.call[0])
            return _with_call(coupons, principal, self.call, self.accrued([date])[0], self.scale([date])[0])
        return pd.concat([coupons, principal]).groupby(level=0).sum()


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

    :param call: ``(date, price)`` of a call exercised by the issuer, as for :class:`FixedRateBond`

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
    call: tuple = None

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

    def ex_date(self, payment):
        """First settlement date that no longer receives the flow paid at ``payment``."""
        return pd.Timestamp(payment)

    def scale(self, dates):
        """Nominal outstanding per unit of original nominal: 1, the bond being bullet."""
        return np.ones(len(dates))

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
        coupons = pd.Series(amounts, index=self.payments).groupby(level=0).sum(min_count=1)
        principal = pd.Series([self.redemption], index=[self.payments[-1]])
        if self.call is not None:
            date = pd.Timestamp(self.call[0])
            period = next(((start, end) for start, end in self.periods if start <= date < end), None)
            accrued = self._interest(*period, date) if period else 0.0
            return _with_call(coupons, principal, self.call, accrued, 1.0)
        amounts[-1] += self.redemption
        return pd.Series(amounts, index=self.payments)


@dataclass
class InflationLinkedBond:
    """Static data of an inflation-linked bond (OAT€i, BTP€i, TIPS): its coupon and its redemption are paid on the
    nominal indexed to a consumer price index.

    The index ratio at a date is the reference index of that date over the reference index of the issue (``base``):
    the reference index of a day interpolates linearly the monthly index of ``lag`` and ``lag - 1`` months before,
    by the day of the month (``lag=3``, the convention of the euro area and United States linkers). The coupon is the
    real coupon times the index ratio at its payment date, the redemption 100 times the index ratio at the maturity,
    floored at 100 when ``floor``. Prices are quoted in real terms, clean, per 100 of nominal: the dirty price per
    unit of nominal is the real clean price plus the real accrued interest, times the index ratio at settlement.

    :param asset: identifier of the bond, its column in the prices
    :param coupon: annual real coupon rate (0.001 for 0.10%)
    :param cpi: monthly levels of the consumer price index (HICP excluding tobacco for the euro area, CPI-U for
        TIPS), indexed by any date of their month
    :param base: reference index of the issue (the base index of the prospectus), by default that of the issue date
    :param floor: the redemption is at least 100 (OAT€i, BTP€i, TIPS)
    :param frequency: coupons per year; ``day_count``, ``calendar``, ``settlement_days`` and ``ex_coupon_days`` as
        for :class:`FixedRateBond`
    """
    asset: str
    issue_date: pd.Timestamp
    maturity: pd.Timestamp
    coupon: float
    cpi: pd.Series
    base: float = None
    lag: int = 3
    floor: bool = True
    frequency: int = 1
    day_count: str = 'ACT/ACT ICMA'
    calendar: str = 'TARGET'
    settlement_days: int = 2
    ex_coupon_days: int = 0

    def __post_init__(self):
        self.issue_date, self.maturity = pd.Timestamp(self.issue_date), pd.Timestamp(self.maturity)
        cpi = self.cpi.copy()
        cpi.index = pd.DatetimeIndex(cpi.index).to_period('M')
        self.cpi = cpi.sort_index()
        self.real = FixedRateBond(self.asset, self.issue_date, self.maturity, self.coupon, self.frequency,
                                  self.day_count, self.calendar, self.settlement_days,
                                  ex_coupon_days=self.ex_coupon_days)
        if self.base is None:
            self.base = float(self.reference_index([self.issue_date])[0])

    def reference_index(self, dates):
        """Daily reference index at ``dates``: NaN when the monthly index is not published yet."""
        values = []
        for date in pd.DatetimeIndex(dates):
            month = date.to_period('M')
            first, second = self.cpi.get(month - self.lag, np.nan), self.cpi.get(month - self.lag + 1, np.nan)
            weight = (date.day - 1) / date.days_in_month
            values.append(first + weight * (second - first))
        return np.array(values, float)

    def index_ratio(self, dates):
        return self.reference_index(dates) / self.base

    def settlement_date(self, date):
        return self.real.settlement_date(date)

    def ex_date(self, payment):
        return self.real.ex_date(payment)

    def scale(self, dates):
        """Index ratio at each date (taken as a settlement date): real prices are multiplied by it."""
        return self.index_ratio(dates)

    def accrued(self, dates):
        """Real accrued interest in percent of the nominal at each date (taken as a settlement date)."""
        return self.real.accrued(dates)

    def clean_price(self, yield_, trade_date):
        """Real clean price in percent of a trade done in real yield at ``trade_date``."""
        return self.real.clean_price(yield_, trade_date)

    def cashflows(self):
        """Payment dates and amounts in percent of the nominal, indexed: NaN when the index is not known yet."""
        coupons, _ = self.real._flows()
        flows = coupons * self.index_ratio(coupons.index)
        final = self.index_ratio([self.maturity])[0]
        if self.floor:
            final = max(final, 1.0) if not np.isnan(final) else np.nan
        redemption = pd.Series([100.0 * final], index=[coupons.index[-1]])
        return pd.concat([flows, redemption]).groupby(level=0).sum(min_count=1)


def _accrued(bond, dates, accrual):
    """Accrued interest in percent at the valuation dates, and their settlement dates."""
    settlement = pd.DatetimeIndex([bond.settlement_date(date) for date in dates])
    if accrual == 'settlement':
        return bond.accrued(settlement), settlement
    if accrual != 'valuation':
        raise ValueError("accrual must be 'settlement' or 'valuation'")
    if np.any(bond.scale(settlement) != 1.0):
        raise ValueError("accrual='valuation' applies to bonds whose prices are quoted on their original nominal")
    accrued = bond.accrued(dates)
    flows = bond.cashflows()
    for payment, amount in flows.iloc[:-1].items():
        # between the ex-date and the payment, the coupon is no longer the holder's
        ex = bond.ex_date(payment)
        accrued[(dates < ex) & (settlement >= ex)] -= amount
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
        dirty = bond.scale(settlement) * (series.to_numpy() + accrued) / 100.0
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
        ex_date = getattr(bond, 'ex_date', pd.Timestamp)
        for k, (payment, amount) in enumerate(flows.items()):
            # a coupon belongs to the trades settled before its ex-date, the redemption to the holders at the end
            j = reference.searchsorted(ex_date(payment) if k < len(flows) - 1 else payment, side='left')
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
        settlement = bond.settlement_date(trade_date)
        executions.at[row, 'price'] = bond.scale([settlement])[0] * (clean + bond.accrued([settlement])[0]) / 100.0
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
