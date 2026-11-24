"""Credit default swaps: valuation from the spread (QuantLib), premiums, credit events.

As an interest rate swap (:mod:`fundshadow.swaps`), a CDS is held as an asset funded by the cash of the fund: one
unit per unit of notional, priced at ``1 + V / 100``, ``V`` being the value of the CDS per 100 of notional for the
side held (protection bought or sold). The premiums (the fixed coupon of the contract, 100 or 500 bp, paid
quarterly at the IMM dates, ACT/360) are cash distributions, received by the seller of protection and paid by the
buyer. After a credit event, the value of the protection sold is ``-(1 - R)`` per unit, ``R`` being the recovery
set by the auction: the position is settled at that value at the date of the event.

Values supplied (the upfront quoted, or the value of the counterparty or the administrator) take priority. Otherwise
the value is computed with QuantLib (mid-point engine): a flat hazard rate is implied from the par spread of the
reference entity at each date (``spreads``), with the recovery assumed by the market, on the discount curve.

The notional of a CDS sold is its exposure to the reference entity, as for a bond.

Usage::

    executions, prices, corporate = prepare_cds(contracts, executions, dates, discount)
    strategy = build_strategy(executions, prices, fx, currencies, 'EUR', dates, corporate)
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fundshadow.bonds import _date, _ql, _timestamp, bond_events


@dataclass
class CreditDefaultSwap:
    """A standard CDS on a reference entity.

    :param asset: identifier of the CDS, its column in the prices
    :param maturity: maturity (an IMM date, 20 June or 20 December)
    :param side: 'sell' for protection sold (long credit), 'buy' for protection bought
    :param coupon: fixed coupon of the contract (0.01 for 100 bp)
    :param start: first day of protection; the premiums accrue from the previous IMM date
    :param spreads: par spreads of the reference entity at the maturity, decimal, by date, for the computed values
    :param recovery: recovery assumed to compute the values (0.4 for senior debt)
    :param credit_event: ``(date, recovery)`` of a credit event and the recovery set by the auction, None for none
    """
    asset: str
    maturity: pd.Timestamp
    side: str = 'sell'
    coupon: float = 0.01
    start: pd.Timestamp = None
    spreads: pd.Series = None
    recovery: float = 0.4
    credit_event: tuple = None

    def __post_init__(self):
        if self.side not in ('buy', 'sell'):
            raise ValueError("side must be 'buy' or 'sell'")
        self.maturity = pd.Timestamp(self.maturity)
        self.start = pd.Timestamp(self.start) if self.start is not None else self.maturity - pd.DateOffset(years=5)
        self._sign = 1.0 if self.side == 'sell' else -1.0
        self.end = pd.Timestamp(self.credit_event[0]) if self.credit_event else self.maturity
        ql = _ql()
        self._schedule = ql.Schedule(_date(ql, self.start), _date(ql, self.maturity), ql.Period(ql.Quarterly),
                                     ql.WeekendsOnly(), ql.Following, ql.Unadjusted, ql.DateGeneration.CDS2015, False)
        contract = self._contract(ql, self.coupon)
        self.premiums = pd.Series([100.0 * self.coupon * flow.accrualPeriod() for flow in
                                   map(ql.as_fixed_rate_coupon, contract.coupons())],
                                  index=[_timestamp(flow.date()) for flow in contract.coupons()])

    def _contract(self, ql, coupon):
        side = ql.Protection.Buyer if self.side == 'buy' else ql.Protection.Seller
        return ql.CreditDefaultSwap(side, 100.0, coupon, self._schedule, ql.Following, ql.Actual360())

    def settlement_date(self, date):
        """Premiums are paid to the party holding the CDS at their payment date."""
        return pd.Timestamp(date)

    def cashflows(self):
        """Premiums received per 100 of notional by payment date (negative for protection bought), then the
        settlement at maturity or at the credit event (its amount is the price of that date)."""
        flows = self._sign * self.premiums[self.premiums.index < self.end]
        last = flows.index[-1] if len(flows) and flows.index[-1] == self.end else None
        return pd.concat([flows[flows.index != last], pd.Series([100.0], index=[self.end])])

    def value(self, date, discount, spread):
        """Value per 100 of notional at ``date`` for the side held, from the par ``spread`` of the reference entity
        and a :class:`fundshadow.curves.ZeroCurve`."""
        ql = _ql()
        settings = ql.Settings.instance()
        previous = settings.evaluationDate
        try:
            settings.evaluationDate = _date(ql, date)
            curve = discount.quantlib(pd.Timestamp(date))
            par = ql.CreditDefaultSwap(ql.Protection.Buyer, 100.0, spread, self._schedule, ql.Following,
                                       ql.Actual360())
            hazard = par.impliedHazardRate(0.0, curve, ql.Actual365Fixed(), self.recovery)
            probability = ql.DefaultProbabilityTermStructureHandle(
                ql.FlatHazardRate(_date(ql, date), ql.QuoteHandle(ql.SimpleQuote(hazard)), ql.Actual365Fixed()))
            contract = self._contract(ql, self.coupon)
            contract.setPricingEngine(ql.MidPointCdsEngine(probability, self.recovery, curve))
            return contract.NPV()
        finally:
            settings.evaluationDate = previous


def cds_prices(contracts, dates, discount=None, values=None):
    """Prices of the CDS per unit of notional, ``1 + value / 100``, at ``dates``; at maturity, the redemption value
    with the last premium; from a credit event, ``R`` for protection sold and ``2 - R`` for protection bought.

    :param values: supplied values per 100 of notional for the side held, one column per CDS, which take priority
    """
    dates = pd.DatetimeIndex(dates)
    columns = {}
    for contract in contracts:
        supplied = values[contract.asset].reindex(dates) if values is not None and contract.asset in values else None
        spreads = None
        if contract.spreads is not None:
            spreads = contract.spreads.sort_index().reindex(contract.spreads.index.union(dates)).ffill().reindex(dates)
        prices = np.full(len(dates), np.nan)
        for k, date in enumerate(dates):
            if contract.credit_event and date >= contract.end:
                prices[k] = 1.0 - contract._sign * (1.0 - contract.credit_event[1])
                continue
            if date >= contract.maturity:
                last = contract.premiums.iloc[-1] if contract.premiums.index[-1] >= contract.maturity else 0.0
                prices[k] = 1.0 + contract._sign * last / 100.0
                continue
            value = supplied.iat[k] if supplied is not None else np.nan
            if np.isnan(value) and spreads is not None and not np.isnan(spreads.iat[k]):
                value = contract.value(date, discount, spreads.iat[k])
            prices[k] = 1.0 + value / 100.0
        columns[contract.asset] = prices
    return pd.DataFrame(columns, index=dates)


def prepare_cds(contracts, executions, dates, discount=None, values=None):
    """Executions, prices and premium events of CDS.

    :param executions: executions of the CDS, with columns ``timestamp``, ``asset``, ``quantity`` (notional, positive
        to enter the side described, negative to unwind it) and optionally ``price``, the value per 100 of notional
        paid by the fund (the upfront and the accrued premium paid when entering, minus the value received when
        unwinding), 0 by default
    :return: ``(executions, prices, corporate)`` for :func:`fundshadow.portfolio.build_strategy`
    """
    prices = cds_prices(contracts, dates, discount, values)
    value = executions['price'] if 'price' in executions else pd.Series(0.0, index=executions.index)
    executions = executions.assign(price=1.0 + value.fillna(0.0).astype(float) / 100.0)
    return executions, prices, bond_events(contracts, dates, prices)
