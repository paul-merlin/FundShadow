"""Performance fees of a share class, provisioned at each valuation date.

The methods follow the AFG-AFTI professional guide on performance fees in UCITS (July 2022), which applies the ESMA
guidelines on performance fees (ESMA34-39-992) and the AMF position DOC-2021-01:

* the reference indicator is an index (a level series in the class currency), a minimal rate of return (hurdle,
  compounded over calendar days) or both (index plus a margin);
* the provision is recomputed at each valuation date, on the assets of the class net of the fixed fees and before
  the performance fee provision (the "assiette"); a decrease of the outperformance reverses the provision, up to
  the provision itself;
* the provision is crystallised (acquired by the management company) at the end of each observation period, once a
  year at the end of the financial year, and the first crystallisation happens at least one year after the launch
  of the class; the part of the provision attached to the redeemed shares is acquired at the redemption, the
  redemptions being counted gross (all the shares redeemed, even when other shares are subscribed the same day) or
  net of the subscriptions of the day;
* an underperformance must be caught up before a provision is recorded again, over a reference period of five years:
  the underperformance of a year is carried over the four following years, the oldest being compensated first;
* optionally, a fee is only charged when the return of the share over the financial year is positive, and the
  provision is capped at a fraction of the assets.

Three methods are available:

``'indexed'`` (actif indicé, the method recommended by the guide)
    A fictitious fund receives the same subscriptions (at the NAV) and redemptions (at its own value per share) as the
    class and earns the return of the reference indicator. The outperformance is the difference between the assets of
    the class before the provision and those of the fictitious fund, reset at the end of each financial year. A
    subscription does not change the provision.
``'reference_nav'`` (VL de référence)
    The outperformance per share is the NAV before the provision minus the NAV at the start of the financial year
    grown at the reference indicator, applied to all the shares. A subscription raises the provision when the fund
    outperforms (volume effect): the guide advises against this method, kept here to measure that transfer between
    investors.
``'hwm'`` (high-water mark)
    The reference is the highest NAV at which a fee was crystallised (the initial price at first), grown at the
    reference indicator since then: a fee is only charged above it, which catches up past losses. With
    ``reference_years``, a high-water mark older than that is reset to the NAV of the end of the financial year.
    Being a per share method, it shares the volume effect of ``'reference_nav'``.

Amounts are in the class currency.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PerformanceFee:
    """Performance fee of a share class.

    :param rate: share of the outperformance provisioned (0.2 for 20%)
    :param method: 'indexed', 'reference_nav' or 'hwm' (see the module documentation)
    :param benchmark: level of the reference index in the class currency, indexed by date (None: no index)
    :param hurdle: minimal annual rate of return added to the index, compounded over calendar days
    :param financial_year: pandas period alias of the financial year, whose end is the crystallisation date
        ('Y-DEC' for a year ending in December, 'Y-JUN' in June)
    :param reference_years: years over which an underperformance must be caught up ('indexed', 'reference_nav'), or
        age beyond which the high-water mark is reset ('hwm', None for the whole life of the class)
    :param positive_return: only charge a fee when the NAV is above the NAV of the start of the financial year
    :param cap: maximal provision as a fraction of the assets of the class before the provision (None: no cap)
    :param first_crystallisation: earliest crystallisation date, by default one year after the launch of the class
    :param flows: 'gross' (default) to count all the shares redeemed at a date, 'net' to count them net of the
        shares subscribed at the same date (a subscription and a redemption of the same investor then cancel out)
    :param equalisation: for the method 'hwm', subscriptions pay the NAV before the provision, the provision per share
        being an equalisation credit of the subscriber (see :mod:`fundshadow.equalisation`)
    """
    rate: float
    method: str = 'indexed'
    benchmark: pd.Series = None
    hurdle: float = 0.0
    financial_year: str = 'Y-DEC'
    reference_years: int = 5
    positive_return: bool = False
    cap: float = None
    first_crystallisation: pd.Timestamp = None
    flows: str = 'gross'
    equalisation: bool = False

    def __post_init__(self):
        if self.method not in ('indexed', 'reference_nav', 'hwm'):
            raise ValueError("method must be 'indexed', 'reference_nav' or 'hwm'")
        if self.flows not in ('gross', 'net'):
            raise ValueError("flows must be 'gross' or 'net'")
        if self.equalisation and self.method != 'hwm':
            raise ValueError("Equalisation applies to the method 'hwm'")


class PerformanceProvision:
    """State of the performance fee provision of a class along the valuation dates (used by
    :func:`fundshadow.fund.run_fund`).

    At each valuation date, :meth:`accrue` gives the provision before the flows, then :meth:`settle` crystallises it
    at the end of a financial year and applies the flows of the date.
    """

    def __init__(self, fee, dates):
        self.fee = fee
        dates = pd.DatetimeIndex(dates)
        days = np.diff(dates.to_numpy().astype('datetime64[D]')).astype(float)
        growth = np.concatenate([[1.0], (1.0 + fee.hurdle) ** (days / 365.0)])
        if fee.benchmark is not None:
            level = fee.benchmark.sort_index()
            level = level.reindex(level.index.union(dates)).ffill().reindex(dates).bfill().to_numpy(float)
            growth[1:] *= level[1:] / level[:-1]
        self.growth = growth
        periods = dates.to_period(fee.financial_year)
        self.year_end = np.zeros(len(dates), bool)
        self.year_end[:-1] = periods[:-1] != periods[1:]
        # the last date ends its financial year if it is the last business day of the year
        self.year_end[-1] = (dates[-1] + pd.offsets.BDay(1)).to_period(fee.financial_year) != periods[-1]
        self.dates = dates
        self.provision = 0.0      # provision after the flows of the previous date
        self.launched = False

    def _launch(self, k, nav):
        self.launched = True
        first = self.fee.first_crystallisation
        self.first = pd.Timestamp(first) if first is not None else self.dates[k] + pd.DateOffset(years=1)
        self.indexed = 0.0        # assets of the fictitious fund ('indexed')
        self.reference = nav      # reference NAV per share ('reference_nav', 'hwm'), before its growth
        self.reference_growth = 1.0
        self.reference_date = self.dates[k]
        self.year_start_nav = nav
        self.counters = []        # underperformances to catch up, oldest first: [age, amount]

    def snapshot(self):
        """State after the flows of the last date settled, in the class currency, for an inventory (None before the
        launch): ``reference`` (reference NAV per share grown at the reference indicator, the high-water mark for
        the method 'hwm'), ``reference_date``, ``year_start_nav``, ``indexed`` (assets of the fictitious fund),
        ``underperformances`` (``(age, amount)`` to catch up, oldest first) and ``first_crystallisation``."""
        if not self.launched:
            return None
        return {'reference': self.reference * self.reference_growth, 'reference_date': self.reference_date,
                'year_start_nav': self.year_start_nav, 'indexed': self.indexed,
                'underperformances': tuple((age, amount) for age, amount in self.counters),
                'first_crystallisation': self.first}

    def restore(self, provision, reference, reference_date, year_start_nav, indexed, underperformances=(),
                first_crystallisation=None):
        """Start from the state of an inventory (see :meth:`snapshot`), the provision after the flows included."""
        self.launched = True
        self.provision = provision
        self.reference, self.reference_growth = reference, 1.0
        self.reference_date = pd.Timestamp(reference_date)
        self.year_start_nav = year_start_nav
        self.indexed = indexed
        self.counters = [[age, amount] for age, amount in underperformances]
        self.first = pd.Timestamp(first_crystallisation)

    def _outperformance(self, gross, shares):
        """Outperformance of the period, in amount for 'indexed', per share otherwise."""
        if self.fee.method == 'indexed':
            return gross - self.indexed
        return gross / shares - self.reference * self.reference_growth

    def accrue(self, k, gross, shares):
        """Provision at date ``k`` before the flows.

        :param gross: assets of the class before the performance fee provision (after the fixed fees)
        :param shares: number of shares before the flows of the date
        """
        if not self.launched or shares == 0:
            return 0.0
        self.indexed *= self.growth[k]
        self.reference_growth *= self.growth[k]
        excess = self._outperformance(gross, shares) - sum(amount for _, amount in self.counters)
        if self.fee.method != 'indexed':
            excess *= shares
        provision = self.fee.rate * max(excess, 0.0)
        if self.fee.positive_return:
            provision = min(provision, max(gross - shares * self.year_start_nav, 0.0))
        if self.fee.cap is not None:
            provision = min(provision, self.fee.cap * gross)
        return provision

    def settle(self, k, gross, provision, shares, subscribed, redeemed, price):
        """Crystallisation at the end of a financial year, then flows of the date.

        :param provision: provision of :meth:`accrue`
        :param shares: number of shares before the flows
        :param subscribed: shares subscribed at the date, at ``price``
        :param redeemed: shares redeemed at the date (positive)
        :return: the amount acquired by the management company at this date
        """
        if self.fee.flows == 'net':
            net = subscribed - redeemed
            subscribed, redeemed = max(net, 0.0), max(-net, 0.0)
        if not self.launched:
            if subscribed > redeemed:
                self._launch(k, price)
                self.indexed = (subscribed - redeemed) * price
            return 0.0
        acquired = 0.0
        if self.year_end[k] and shares and self.dates[k] >= self.first:
            outperformance = self._outperformance(gross, shares)
            self._catch_up(outperformance)
            net_nav = (gross - provision) / shares
            acquired += provision
            provision = 0.0
            if self.fee.method == 'indexed':
                self.indexed = gross - acquired
            elif self.fee.method == 'reference_nav' or acquired > 0 or (
                    self.fee.reference_years is not None
                    and self.dates[k] >= self.reference_date + pd.DateOffset(years=self.fee.reference_years)):
                self.reference, self.reference_growth, self.reference_date = net_nav, 1.0, self.dates[k]
            self.year_start_nav = net_nav
        if redeemed > 0 and shares:
            # the redeemed shares leave with their part of the fictitious fund, at its value per share
            kept = max(1.0 - redeemed / shares, 0.0)
            acquired += provision * (1.0 - kept)
            provision *= kept
            self.indexed *= kept
            if self.fee.method == 'indexed':
                self.counters = [[age, amount * kept] for age, amount in self.counters]
        if subscribed > 0:
            self.indexed += subscribed * price
        self.provision = provision
        return acquired

    def _catch_up(self, outperformance):
        """Underperformances carried at the end of a financial year ('indexed' and 'reference_nav')."""
        if self.fee.method == 'hwm':
            return
        if outperformance > 0:
            for counter in self.counters:  # the oldest underperformance is compensated first
                used = min(counter[1], outperformance)
                counter[1] -= used
                outperformance -= used
        else:
            self.counters.append([-1, -outperformance])
        horizon = self.fee.reference_years - 1 if self.fee.reference_years is not None else np.inf
        self.counters = [[age + 1, amount] for age, amount in self.counters if amount > 0 and age + 1 < horizon]
