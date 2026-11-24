"""Interest rate curves: zero curves by date, bootstrapped from market quotes with QuantLib.

A :class:`ZeroCurve` holds, at each date, continuously compounded zero rates (ACT/365F) at tenors in years,
supplied. A :class:`BootstrappedCurve` holds, at each date, the QuantLib curve bootstrapped from the quotes of the
market (:func:`bootstrap`), which it reproduces exactly:

* an overnight curve (ESTR, SOFR, SONIA) from the par rates of overnight indexed swaps of all maturities, the curve
  that discounts collateralised derivatives;
* a Euribor curve (3 or 6 months) from the deposit of its tenor and the par rates of the swaps against it (fixed
  leg annual, 30/360), discounted on the overnight curve when given (dual curve), on itself otherwise.

Both give the discount factors at a date (``discount``) and the curve of a date for QuantLib (``quantlib``); a
bootstrapped curve can be sampled into a :class:`ZeroCurve` to be saved or inspected (``zero_curve``).
"""
import numpy as np
import pandas as pd

GRID = np.unique(np.concatenate([np.arange(1, 24) / 12, np.arange(8, 40) / 4, np.arange(10, 51)]))


def _ql():
    try:
        import QuantLib
    except ImportError as error:  # pragma: no cover
        raise ImportError('Bootstrapping curves needs QuantLib: pip install fundshadow[pricing]') from error
    return QuantLib


class ZeroCurve:
    """Zero-coupon curves by date: continuously compounded zero rates (ACT/365F) at tenors in years, linearly
    interpolated and flat beyond the first and last tenors.

    :param rates: DataFrame indexed by date, one column per tenor in years (0.25, 1, 2, 5...)
    """

    def __init__(self, rates):
        self.rates = rates.sort_index()
        self.tenors = np.asarray(rates.columns, float)

    def _row(self, date):
        position = self.rates.index.searchsorted(pd.Timestamp(date), side='right') - 1
        if position < 0:
            raise ValueError('No curve before {:%Y-%m-%d}'.format(pd.Timestamp(date)))
        return self.rates.iloc[position].to_numpy(float)

    def discount(self, date, targets):
        """Discount factors at ``date`` to the dates ``targets``."""
        date = pd.Timestamp(date)
        years = np.maximum((pd.DatetimeIndex(targets) - date).days.to_numpy() / 365.0, 0.0)
        return np.exp(-np.interp(years, self.tenors, self._row(date)) * years)

    def quantlib(self, date):
        """The curve at ``date`` as a QuantLib handle, with the same interpolation."""
        ql = _ql()
        today = ql.Date(date.day, date.month, date.year)
        zeros = self._row(date)
        points = {today: zeros[0]}
        for tenor, zero in zip(self.tenors, zeros):
            points.setdefault(today + int(round(tenor * 365)), zero)
        points[today + 365 * 100] = zeros[-1]  # flat beyond the last tenor
        curve = ql.ZeroCurve(list(points), list(points.values()), ql.Actual365Fixed())
        curve.enableExtrapolation()
        return ql.YieldTermStructureHandle(curve)


class BootstrappedCurve:
    """QuantLib curves by date (:func:`bootstrap`): at a date, the curve of the last date before it."""

    def __init__(self, dates, curves):
        self.dates, self.curves = pd.DatetimeIndex(dates), curves

    def _curve(self, date):
        position = self.dates.searchsorted(pd.Timestamp(date), side='right') - 1
        if position < 0:
            raise ValueError('No curve before {:%Y-%m-%d}'.format(pd.Timestamp(date)))
        return self.curves[position]

    def discount(self, date, targets):
        """Discount factors at ``date`` to the dates ``targets``."""
        ql = _ql()
        curve = self._curve(date)
        date = pd.Timestamp(date)

        def factor(day):
            return curve.discount(ql.Date(day.day, day.month, day.year))

        start = factor(date)
        return np.array([factor(max(target, date)) / start for target in pd.DatetimeIndex(targets)])

    def quantlib(self, date):
        """The curve at ``date`` as a QuantLib handle, seen from ``date``."""
        ql = _ql()
        handle = ql.YieldTermStructureHandle(self._curve(date))
        today = ql.Date(date.day, date.month, date.year)
        if handle.referenceDate() == today:
            return handle
        implied = ql.ImpliedTermStructure(handle, today)
        implied.enableExtrapolation()
        return ql.YieldTermStructureHandle(implied)

    def zero_curve(self, grid=GRID):
        """The curves sampled at ``grid`` (tenors in years) as continuously compounded zero rates."""
        ql = _ql()
        rows = [[curve.zeroRate(float(years), ql.Continuous).rate() for years in grid] for curve in self.curves]
        return ZeroCurve(pd.DataFrame(rows, index=self.dates, columns=list(grid)))


def _overnight_index(ql, name):
    return {'ESTR': ql.Estr, 'SOFR': ql.Sofr, 'SONIA': ql.Sonia}[name]()


def bootstrap(quotes, index='ESTR', discount=None):
    """Curves bootstrapped every day from par rates.

    :param quotes: DataFrame indexed by date, one column per tenor as a string ('1W', '1M', '3M', '1Y', '10Y'...),
        par rates in decimal (0.025 for 2.5%); missing quotes are left out of the day's curve
    :param index: 'ESTR', 'SOFR' or 'SONIA' for an overnight curve from overnight indexed swaps; 'EURIBOR3M' or
        'EURIBOR6M' for a Euribor curve from its deposit (the column of its tenor, '3M' or '6M') and the swaps
        against it (the longer tenors)
    :param discount: for a Euribor curve, the overnight curve that discounts the swaps (dual curve)
    :rtype: BootstrappedCurve
    """
    ql = _ql()
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    curves = []
    try:
        for date, row in quotes.sort_index().iterrows():
            today = ql.Date(date.day, date.month, date.year)
            settings.evaluationDate = today
            row = row.dropna()
            if index in ('ESTR', 'SOFR', 'SONIA'):
                overnight = _overnight_index(ql, index)
                helpers = [ql.OISRateHelper(2, ql.Period(tenor), ql.QuoteHandle(ql.SimpleQuote(rate)), overnight)
                           for tenor, rate in row.items()]
            elif index in ('EURIBOR3M', 'EURIBOR6M'):
                tenor = index[-2:]
                ibor = ql.Euribor3M() if tenor == '3M' else ql.Euribor6M()
                discounting = discount.quantlib(date) if discount is not None else ql.YieldTermStructureHandle()
                helpers = [ql.DepositRateHelper(ql.QuoteHandle(ql.SimpleQuote(row[tenor])), ibor)]
                for maturity, rate in row.drop(tenor).items():
                    if ql.Period(maturity) <= ql.Period(tenor):
                        continue
                    helpers.append(ql.SwapRateHelper(
                        ql.QuoteHandle(ql.SimpleQuote(rate)), ql.Period(maturity), ql.TARGET(), ql.Annual,
                        ql.Unadjusted, ql.Thirty360(ql.Thirty360.BondBasis), ibor, ql.QuoteHandle(),
                        ql.Period(0, ql.Days), discounting))
            else:
                raise ValueError("index must be 'ESTR', 'SOFR', 'SONIA', 'EURIBOR3M' or 'EURIBOR6M'")
            curve = ql.PiecewiseLogLinearDiscount(today, helpers, ql.Actual365Fixed())
            # frozen at its nodes: the helpers would move with the evaluation date of QuantLib
            nodes = list(curve.dates())
            frozen = ql.DiscountCurve(nodes, [curve.discount(node) for node in nodes], ql.Actual365Fixed())
            frozen.enableExtrapolation()
            curves.append(frozen)
    finally:
        settings.evaluationDate = previous
    return BootstrappedCurve(quotes.sort_index().index, curves)
