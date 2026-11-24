"""Credit default swaps, single-name or on an index: valuation from the spread or the price, premiums, credit events.

As an interest rate swap (:mod:`fundshadow.swaps`), a CDS is held as an asset funded by the cash of the fund: one
unit per unit of notional, priced at ``1 + V / 100``, ``V`` being the value of the CDS per 100 of notional for the
side held (protection bought or sold), accrued premium included. The premiums (the fixed coupon of the contract, 100
or 500 bp, paid quarterly at the IMM dates, ACT/360) are cash distributions, received by the seller of protection and
paid by the buyer.

A credit event on a reference entity is settled at the recovery ``R`` set by the auction: the seller of protection
pays ``1 - R`` per unit of the notional of that entity, and receives the premium accrued since the last coupon date.

* A single-name CDS ends there: the position is settled at the date given for the event.
* A CDS on an index (iTraxx Europe, iTraxx Crossover, CDX) covers ``entities`` names of equal weight. A credit event
  settles the share of the defaulted name, ``1 / m`` of the notional when ``m`` names remain, and the contract goes on
  with the others: the position loses that share of its notional, as in a corporate action
  (:mod:`fundshadow.portfolio`), and its price is then the price of the new version of the index.

Values supplied (the upfront, or the value of the counterparty or the administrator) take priority. Otherwise the
value is computed with the ISDA standard model (QuantLib), which converts the quoted spreads into upfronts: at each
date, a flat hazard rate is implied from the quoted spread (``spreads``), the spread at which a new contract is worth
nothing net of the accrued premium, with the recovery assumed by the market (40% for the indices and senior debt), on
the discount curve; an index is valued as a single name on its spread, as the market quotes it. The accrued premium
runs to the day after the date (the step-in date of a trade), the day of the maturity included. An index quoted in
price (CDX High Yield) is valued from its price (``prices``): ``price - 100`` plus the accrued premium for the
seller.

The notional of a CDS sold is its exposure to the reference entities, as for a bond.

Usage::

    executions, prices, corporate = prepare_cds(contracts, executions, dates, discount)
    strategy = build_strategy(executions, prices, fx, currencies, 'EUR', dates, corporate)

A fund rolls its index every six months (the new series of March and September) by unwinding the old series and
entering the new one: two executions, each series being a contract.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fundshadow.bonds import _date, _ql, _timestamp, bond_events


@dataclass
class CreditDefaultSwap:
    """A standard CDS on a reference entity or on an index.

    :param asset: identifier of the CDS, its column in the prices
    :param maturity: maturity (an IMM date, 20 June or 20 December)
    :param side: 'sell' for protection sold (long credit), 'buy' for protection bought
    :param coupon: fixed coupon of the contract (0.01 for 100 bp)
    :param start: first day of protection; the premiums accrue from the previous IMM date
    :param spreads: par spreads at the maturity (of the entity or of the index), decimal, by date
    :param recovery: recovery assumed to compute the values (0.4 for senior debt and the indices)
    :param credit_events: ``[(date, recovery), ...]``: the credit events and the recoveries set by the auctions, the
        date being that of the settlement; a single ``(date, recovery)`` is accepted
    :param entities: number of names of the index (125 for iTraxx Europe and CDX IG, 75 for iTraxx Crossover, 100
        for CDX High Yield), 1 for a single-name CDS
    :param prices: clean prices per 100 of the index by date, for an index quoted in price (CDX High Yield)
    """
    asset: str
    maturity: pd.Timestamp
    side: str = 'sell'
    coupon: float = 0.01
    start: pd.Timestamp = None
    spreads: pd.Series = None
    recovery: float = 0.4
    credit_events: list = None
    entities: int = 1
    prices: pd.Series = None

    def __post_init__(self):
        if self.side not in ('buy', 'sell'):
            raise ValueError("side must be 'buy' or 'sell'")
        self.maturity = pd.Timestamp(self.maturity)
        self.start = pd.Timestamp(self.start) if self.start is not None else self.maturity - pd.DateOffset(years=5)
        self._sign = 1.0 if self.side == 'sell' else -1.0
        events = self.credit_events or []
        if len(events) == 2 and not isinstance(events[0], (tuple, list)):
            events = [events]
        self.credit_events = sorted((pd.Timestamp(date), float(recovery)) for date, recovery in events)
        if len(self.credit_events) > self.entities:
            raise ValueError('More credit events than entities')
        if self.entities == 1 and self.credit_events:
            self.end = self.credit_events[0][0]
        else:
            self.end = self.maturity
        ql = _ql()
        self._schedule = ql.Schedule(_date(ql, self.start), _date(ql, self.maturity), ql.Period(ql.Quarterly),
                                     ql.WeekendsOnly(), ql.Following, ql.Unadjusted, ql.DateGeneration.CDS2015, False)
        coupons = list(map(ql.as_fixed_rate_coupon, self._contract(ql, self.coupon).coupons()))
        self.premiums = pd.Series([100.0 * self.coupon * flow.accrualPeriod() for flow in coupons],
                                  index=[_timestamp(flow.date()) for flow in coupons])
        self._accruals = [(_timestamp(flow.accrualStartDate()), _timestamp(flow.accrualEndDate())) for flow in coupons]

    def _contract(self, ql, coupon, side=None, trade=None, rebates=False):
        """The contract as QuantLib builds it with the ISDA conventions: a new trade at ``trade`` (protection from
        the next day, the accrued premium rebated) when ``rebates``, the contract held otherwise."""
        if side is None:
            side = ql.Protection.Buyer if self.side == 'buy' else ql.Protection.Seller
        protection = trade + 1 if rebates else _date(ql, self.start)
        return ql.CreditDefaultSwap(side, 100.0, coupon, self._schedule, ql.Following, ql.Actual360(), True, True,
                                    protection, ql.FaceValueClaim(), ql.Actual360(True), rebates,
                                    trade if trade is not None else ql.Date(), 3)

    def settlement_date(self, date):
        """Premiums are paid to the party holding the CDS at their payment date."""
        return pd.Timestamp(date)

    def accrued(self, date):
        """Premium accrued at ``date`` since the last coupon date, per 100 of notional, received by the seller
        (ACT/360, to the next day: the step-in date of a trade, the day of a credit event included)."""
        date = pd.Timestamp(date)
        for start, end in self._accruals:
            if start <= date < end or (date == end and end == self._accruals[-1][1]):
                return 100.0 * self.coupon * min((date - start).days + 1, (end - start).days + 1) / 360.0
        return 0.0

    def default_price(self, date, recovery):
        """Price per unit of the notional of a defaulted entity, settled at ``date``: the recovery, and the accrued
        premium received by the seller."""
        return 1.0 + self._sign * (-(1.0 - recovery) + self.accrued(date) / 100.0)

    def cashflows(self):
        """Premiums received per 100 of notional by payment date (negative for protection bought), then the
        settlement at maturity or at the credit event of a single name (its amount is the price of that date)."""
        flows = self._sign * self.premiums[self.premiums.index < self.end]
        last = flows.index[-1] if len(flows) and flows.index[-1] == self.end else None
        return pd.concat([flows[flows.index != last], pd.Series([100.0], index=[self.end])])

    def value(self, date, discount, spread):
        """Value per 100 of notional at ``date`` for the side held, accrued premium included, from the quoted
        ``spread`` and a discount curve (:mod:`fundshadow.curves`), with the ISDA standard model."""
        ql = _ql()
        settings = ql.Settings.instance()
        previous = settings.evaluationDate
        try:
            today = _date(ql, date)
            settings.evaluationDate = today
            curve = discount.quantlib(pd.Timestamp(date))
            par = self._contract(ql, spread, ql.Protection.Buyer, today, rebates=True)
            hazard = par.impliedHazardRate(0.0, curve, ql.Actual365Fixed(), self.recovery, 1e-12,
                                           ql.CreditDefaultSwap.ISDA)
            probability = ql.DefaultProbabilityTermStructureHandle(
                ql.FlatHazardRate(today, ql.QuoteHandle(ql.SimpleQuote(hazard)), ql.Actual365Fixed()))
            contract = self._contract(ql, self.coupon, trade=today)
            contract.setPricingEngine(ql.IsdaCdsEngine(probability, self.recovery, curve))
            return contract.NPV()
        finally:
            settings.evaluationDate = previous

    def value_from_price(self, date, price):
        """Value per 100 of notional at ``date`` for the side held, from the clean price per 100 of an index quoted
        in price."""
        return self._sign * (price - 100.0 + self.accrued(date))


def _on(series, dates):
    if series is None:
        return None
    series = series.sort_index()
    return series.reindex(series.index.union(dates)).ffill().reindex(dates)


def cds_prices(contracts, dates, discount=None, values=None):
    """Prices of the CDS per unit of notional, ``1 + value / 100``, at ``dates``; at maturity, the redemption value
    with the last premium; from the credit event of a single name, its settlement price
    (:meth:`CreditDefaultSwap.default_price`).

    :param values: supplied values per 100 of notional for the side held, accrued premium included, one column per
        CDS, which take priority
    """
    dates = pd.DatetimeIndex(dates)
    columns = {}
    for contract in contracts:
        supplied = values[contract.asset].reindex(dates) if values is not None and contract.asset in values else None
        spreads, quoted = _on(contract.spreads, dates), _on(contract.prices, dates)
        prices = np.full(len(dates), np.nan)
        for k, date in enumerate(dates):
            if contract.entities == 1 and contract.credit_events and date >= contract.end:
                prices[k] = contract.default_price(contract.end, contract.credit_events[0][1])
                continue
            if date >= contract.maturity:
                last = contract.premiums.iloc[-1] if contract.premiums.index[-1] >= contract.maturity else 0.0
                prices[k] = 1.0 + contract._sign * last / 100.0
                continue
            value = supplied.iat[k] if supplied is not None else np.nan
            if np.isnan(value) and quoted is not None and not np.isnan(quoted.iat[k]):
                value = contract.value_from_price(date, quoted.iat[k])
            if np.isnan(value) and spreads is not None and not np.isnan(spreads.iat[k]):
                value = contract.value(date, discount, spreads.iat[k])
            prices[k] = 1.0 + value / 100.0
        columns[contract.asset] = prices
    return pd.DataFrame(columns, index=dates)


def default_events(contracts, dates, prices):
    """Credit events of the names of indices as corporate actions: per unit held, ``1 / m`` of the notional is
    settled at its :meth:`CreditDefaultSwap.default_price` when ``m`` names remain, the rest is kept at the price of
    the new version of the index."""
    dates = pd.DatetimeIndex(dates)
    rows = []
    for contract in contracts:
        if contract.entities == 1:
            continue
        for k, (date, recovery) in enumerate(contract.credit_events):
            j = dates.searchsorted(date, side='left')
            if j == 0 or j == len(dates):
                continue
            weight = 1.0 / (contract.entities - k)
            close = prices[contract.asset].iat[j]
            cash = 1.0 + weight * contract.default_price(date, recovery) / close
            obtained = 1.0 - weight
            rows.append({'date': dates[j], 'asset': contract.asset, 'ratio': obtained + cash - 1.0,
                         'obtained': obtained, 'cash': cash})
    return pd.DataFrame(rows, columns=['date', 'asset', 'ratio', 'obtained', 'cash'])


def prepare_cds(contracts, executions, dates, discount=None, values=None):
    """Executions, prices, premium and credit events of CDS.

    :param executions: executions of the CDS, with columns ``timestamp``, ``asset``, ``quantity`` (notional, positive
        to enter the side described, negative to unwind it) and optionally ``price``, the value per 100 of notional
        of the side described, accrued premium included: paid by the fund when entering (the upfront and the
        accrued premium), received when unwinding; 0 by default
    :return: ``(executions, prices, corporate)`` for :func:`fundshadow.portfolio.build_strategy`
    """
    prices = cds_prices(contracts, dates, discount, values)
    value = executions['price'] if 'price' in executions else pd.Series(0.0, index=executions.index)
    executions = executions.assign(price=1.0 + value.fillna(0.0).astype(float) / 100.0)
    events = [frame for frame in (bond_events(contracts, dates, prices), default_events(contracts, dates, prices))
              if len(frame)]
    corporate = pd.concat(events, ignore_index=True) if events else bond_events(contracts, dates, prices)
    return executions, prices, corporate.sort_values('date', kind='stable').reset_index(drop=True)
