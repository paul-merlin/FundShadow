"""Interest rate swaps: valuation on zero curves, net coupons, unwind.

A swap costs nothing to enter at the market rate. As for futures (:mod:`fundshadow.futures`), it is held as an asset
funded by the cash of the fund, which bears no interest: one unit per unit of notional, priced at ``1 + V / 100``,
``V`` being the value of the swap per 100 of notional for the side held. The position is then worth the value of the
swap net of its funding, its PnL splits into execution and holding PnL like any asset, and its value is its notional.
As for bonds (:mod:`fundshadow.bonds`), the net coupons exchanged are cash distributions at their payment dates, and
the fictitious notional is redeemed at maturity.

The legs are the static data of bonds: a :class:`fundshadow.bonds.FixedRateBond` and a
:class:`fundshadow.bonds.FloatingRateBond`, whose fixings give the coupons already fixed; their period ends are
adjusted to business days as in the market with ``adjustment='modified_following'``. The value is the sum of the
remaining net coupons, discounted on the ``discount`` curve (ESTR for collateralised swaps), the floating coupons
not fixed yet being projected on the ``projection`` curve (Euribor 3 months), or on the discount curve without it.
The curves are :class:`fundshadow.curves.ZeroCurve`, supplied or bootstrapped from the quotes of the market.
Values supplied (by the counterparty or the administrator) take priority.

Usage::

    executions, prices, corporate = prepare_swaps(swaps, executions, dates, discount, projection)
    strategy = build_strategy(executions, prices, fx, currencies, 'EUR', dates, corporate)
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fundshadow.bonds import FixedRateBond, FloatingRateBond, bond_events
from fundshadow.curves import ZeroCurve, days  # noqa: F401 (ZeroCurve re-exported)


@dataclass
class InterestRateSwap:
    """An interest rate swap.

    :param asset: identifier of the swap, its column in the prices
    :param fixed: the fixed leg, as a :class:`fundshadow.bonds.FixedRateBond` (its redemption is ignored)
    :param floating: the floating leg, as a :class:`fundshadow.bonds.FloatingRateBond` with the history of its index
    :param receive: the leg received by the fund, 'fixed' or 'floating'
    """
    asset: str
    fixed: FixedRateBond
    floating: FloatingRateBond
    receive: str = 'fixed'

    def __post_init__(self):
        if self.receive not in ('fixed', 'floating'):
            raise ValueError("receive must be 'fixed' or 'floating'")
        self.maturity = max(self.fixed.maturity, self.floating.maturity)
        flows = self.fixed.cashflows()
        flows.iloc[-1] -= self.fixed.redemption
        self._fixed = flows
        self._sign = 1.0 if self.receive == 'fixed' else -1.0

    def settlement_date(self, date):
        """Coupons are paid to the party holding the swap at their payment date."""
        return pd.Timestamp(date)

    def cashflows(self):
        """Net coupons received per 100 of notional by payment date (NaN when not fixed yet), the last one including
        the redemption of the fictitious notional."""
        floating = pd.Series(self._arrays()['amounts'], index=self.floating.payments).groupby(level=0).sum(
            min_count=1)
        dates = self._fixed.index.union(floating.index)
        net = self._sign * (self._fixed.reindex(dates, fill_value=0.0) - floating.reindex(dates, fill_value=0.0))
        net.iloc[-1] += 100.0
        return net

    def _arrays(self):
        """Dates of the flows as days, the coupons known from the fixings, computed once."""
        if getattr(self, '_cache', None) is None:
            leg = self.floating
            starts = days([start for start, _ in leg.periods])
            ends = days([end for _, end in leg.periods])
            if leg.rate == 'term':
                observed = days([leg._advance(start, -leg.fixing_days) for start, _ in leg.periods])
            else:
                observed = ends
            last = days([leg.fixings.index[-1]])[0]
            amounts = np.array([leg._interest(start, end, end) if seen <= last else np.nan
                                for (start, end), seen in zip(leg.periods, observed)])
            self._cache = dict(
                fixed_days=days(self._fixed.index), fixed=self._fixed.to_numpy(float), starts=starts, ends=ends,
                payments=days(leg.payments), observed=observed, last=last, amounts=amounts,
                fractions=np.array([leg._year_fraction(start, end) for start, end in leg.periods]))
        return self._cache

    def value(self, date, discount, projection=None):
        """Value of the swap per 100 of notional at ``date`` for the fund: the net coupons paid after ``date``,
        discounted."""
        date = pd.Timestamp(date)
        day = days([date])[0]
        arrays, leg = self._arrays(), self.floating
        fixed_alive = arrays['fixed_days'] > day
        alive = arrays['payments'] > day
        known = alive & (arrays['observed'] <= min(day, arrays['last']))
        floating = np.where(known, arrays['amounts'], 0.0)
        unknown = np.flatnonzero(alive & ~known)
        if len(unknown):
            curve = projection or discount
            starts, ends = arrays['starts'][unknown], arrays['ends'][unknown]
            factors = curve.discount_days(day, np.concatenate([np.maximum(starts, day), ends]))
            growth = factors[:len(unknown)] / factors[len(unknown):]
            fractions = arrays['fractions'][unknown]
            if leg.rate == 'term':  # fixed before the start of the period, which is after the date
                index = (growth - 1.0) / fractions
                if leg.index_floor is not None:
                    index = np.maximum(index, leg.index_floor)
                floating[unknown] = 100.0 * (index + leg.spread) * fractions
            else:
                current = starts < day  # compounded rate of the current period: the part observed, then the curve
                for k in np.flatnonzero(current):
                    start, end = leg.periods[unknown[k]]
                    observed = leg._interest(start, end, date) / 100.0 - leg.spread * leg._year_fraction(start, date)
                    growth[k] *= 1.0 + observed
                floating[unknown] = 100.0 * (growth - 1.0 + leg.spread * fractions)
        targets = np.concatenate([arrays['fixed_days'][fixed_alive], arrays['payments'][alive]])
        if not len(targets):
            return 0.0
        factors = discount.discount_days(day, targets)
        flows = np.concatenate([arrays['fixed'][fixed_alive], -floating[alive]])
        return self._sign * float((flows * factors).sum())


def swap_prices(swaps, dates, discount, projection=None, values=None):
    """Prices of the swaps per unit of notional, ``1 + value / 100``, at ``dates``; at maturity, the redemption value
    with the last net coupon.

    :param values: supplied values per 100 of notional, one column per swap, which take priority
    """
    dates = pd.DatetimeIndex(dates)
    columns = {}
    for swap in swaps:
        supplied = values[swap.asset].reindex(dates) if values is not None and swap.asset in values else None
        prices = np.full(len(dates), np.nan)
        flows = swap.cashflows()
        for k, date in enumerate(dates):
            if date >= swap.maturity:
                prices[k] = flows.iloc[-1] / 100.0
                continue
            value = supplied.iat[k] if supplied is not None else np.nan
            if np.isnan(value):
                value = swap.value(date, discount, projection)
            prices[k] = 1.0 + value / 100.0
        columns[swap.asset] = prices
    return pd.DataFrame(columns, index=dates)


def prepare_swaps(swaps, executions, dates, discount, projection=None, values=None):
    """Executions, prices and coupon events of swaps.

    :param executions: executions of the swaps, with columns ``timestamp``, ``asset``, ``quantity`` (notional,
        positive to enter the swap as described, negative to unwind it) and optionally ``price``, the value of the
        swap per 100 of notional for the side described: paid by the fund when entering (an upfront), received
        when unwinding; 0 by default (a swap dealt at the market rate)
    :return: ``(executions, prices, corporate)`` for :func:`fundshadow.portfolio.build_strategy`
    """
    prices = swap_prices(swaps, dates, discount, projection, values)
    value = executions['price'] if 'price' in executions else pd.Series(0.0, index=executions.index)
    executions = executions.assign(price=1.0 + value.fillna(0.0).astype(float) / 100.0)
    return executions, prices, bond_events(swaps, dates, prices)
