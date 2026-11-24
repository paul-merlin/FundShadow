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
from fundshadow.curves import ZeroCurve  # noqa: F401 (re-exported)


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

    def _floating_flows(self, date=None, curve=None):
        """Floating coupons per 100 by payment date: fixed ones from the fixings, the others projected at ``date``
        on ``curve`` (NaN without a curve)."""
        leg = self.floating
        flows = []
        for (start, end), payment in zip(leg.periods, leg.payments):
            if date is not None and payment <= date:
                flows.append(np.nan)
                continue
            known = (leg._advance(start, -leg.fixing_days) if leg.rate == 'term' else end) <= (
                leg.fixings.index[-1] if date is None else min(date, leg.fixings.index[-1]))
            if known:
                flows.append(leg._interest(start, end, end))
            elif curve is None:
                flows.append(np.nan)
            else:
                flows.append(self._projected(start, end, date, curve))
        return pd.Series(flows, index=leg.payments).groupby(level=0).sum(min_count=1)

    def _projected(self, start, end, date, curve):
        """Coupon per 100 of a period not fixed at ``date``, from the forward rates of ``curve``."""
        leg = self.floating
        fraction = leg._year_fraction(start, end)
        if leg.rate == 'term':  # fixed before the start of the period, which is after the date
            factors = curve.discount(date, [start, end])
            index = (factors[0] / factors[1] - 1.0) / fraction
            if leg.index_floor is not None:
                index = max(index, leg.index_floor)
            return 100.0 * (index + leg.spread) * fraction
        if start >= date:
            factors = curve.discount(date, [start, end])
            growth = factors[0] / factors[1]
        else:  # compounded rate of the current period: the part observed, then the curve
            observed = leg._interest(start, end, date) / 100.0 - leg.spread * leg._year_fraction(start, date)
            factors = curve.discount(date, [date, end])
            growth = (1.0 + observed) * factors[0] / factors[1]
        return 100.0 * (growth - 1.0 + leg.spread * fraction)

    def cashflows(self):
        """Net coupons received per 100 of notional by payment date (NaN when not fixed yet), the last one including
        the redemption of the fictitious notional."""
        floating = self._floating_flows()
        dates = self._fixed.index.union(floating.index)
        net = self._sign * (self._fixed.reindex(dates, fill_value=0.0) - floating.reindex(dates, fill_value=0.0))
        net.iloc[-1] += 100.0
        return net

    def value(self, date, discount, projection=None):
        """Value of the swap per 100 of notional at ``date`` for the fund: the net coupons paid after ``date``,
        discounted."""
        date = pd.Timestamp(date)
        floating = self._floating_flows(date, projection or discount)
        fixed = self._fixed[self._fixed.index > date]
        floating = floating[floating.index > date]
        dates = fixed.index.union(floating.index)
        if dates.empty:
            return 0.0
        net = fixed.reindex(dates, fill_value=0.0) - floating.reindex(dates, fill_value=0.0)
        return self._sign * float((net.to_numpy() * discount.discount(date, dates)).sum())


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
