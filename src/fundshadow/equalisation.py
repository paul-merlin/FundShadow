"""Equalisation of a performance fee, lot by lot (equalisation credits and debits).

With a performance fee computed on the class (:mod:`fundshadow.fees`, method 'hwm'), every share bears the same
provision per share, whatever its date of subscription. Equalisation makes each investor pay the fee on its own
performance only, while the class keeps a single NAV. Each subscription is a lot:

* subscribed above the high-water mark, while a provision is accrued, the lot pays the NAV plus an **equalisation
  credit** equal to the provision per share, that is the NAV before the provision, so that the subscription does not
  dilute the provision of the other shares (:class:`fundshadow.fees.PerformanceFee` with ``equalisation=True``).
  The credit is part of the provision of the class and follows it, without exceeding its initial amount:
  ``min(credit at subscription, provision per share)``. At the crystallisation, what is left is converted into new
  shares of the lot at the NAV, out of the fee crystallised: the lot gets back the part of the class fee that
  rewards the performance before its subscription;
* subscribed below the high-water mark, the lot owes the fee on its own gain up to the high-water mark, which the
  class does not charge: the **equalisation debit** ``rate * (min(G, H) - G0)`` per share, ``G`` being the NAV per
  share before the provision, ``H`` the high-water mark and ``G0`` the value of ``G`` at the subscription. At the
  crystallisation, it is paid to the management company by redeeming shares of the lot at the NAV.

After a crystallisation, the lot starts again from the NAV of that date, as all the other shares. A lot redeemed
before receives its credit and pays its debit with the proceeds of the redemption.

The conversions and the redemptions of the crystallisations are flows of the class at its NAV, and leave the NAV
per share unchanged (the provision of the method 'hwm' is computed per share): adding them to the flows of
:func:`fundshadow.fund.run_fund` gives the fund with its equalisation, exactly. The fee of the management company is
then the fee crystallised by the class, plus the debits, minus the credits converted or paid back (``fees``).

Usage::

    history = run_fund(strategy, flows, classes, fx, 'EUR')
    result = equalise(history, 'A', lots_from_flows(flows, 'A'))
    history = run_fund(strategy, pd.concat([flows, result.flows]), classes, fx, 'EUR')
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Equalisation:
    """Result of :func:`equalise`.

    ``lots`` has a (date, lot) index with, per lot in the class currency: ``shares`` (after the flows of the date),
    ``credit`` and ``debit`` (per share, before the flows), ``value`` (the shares at the NAV plus the credit minus
    the debit). ``flows`` are the flows of the crystallisations, for :func:`fundshadow.fund.run_fund`. ``fees`` are the
    adjustments of the fee of the management company by date, in the class currency: the debits paid, minus the
    credits converted into shares or paid back on a redemption.
    """
    lots: pd.DataFrame
    flows: pd.DataFrame
    fees: pd.Series


def lots_from_flows(flows, share_class):
    """One lot per subscription of ``share_class`` in ``flows`` (as for :func:`fundshadow.fund.run_fund`), indexed
    by the row of the flow."""
    rows = flows[(flows['share_class'] == share_class) & (flows['delta_shares'] > 0)]
    return pd.DataFrame({'timestamp': pd.to_datetime(rows['timestamp']), 'shares': rows['delta_shares']},
                        index=rows.index)


def equalise(history, share_class, lots):
    """Equalisation credits and debits of the lots of ``share_class``.

    :param history: result of :func:`fundshadow.fund.run_fund`, the class having a performance fee of method 'hwm' with
        ``equalisation=True``
    :param lots: DataFrame indexed by lot, with the columns ``timestamp`` (subscription), ``shares`` and optionally
        ``redemption`` (timestamp at which the whole lot is redeemed, NaT if never)
    :rtype: Equalisation
    """
    fee = history.share_classes[share_class].performance_fee
    if fee is None or not fee.equalisation:
        raise ValueError('The performance fee of {} is not equalised'.format(share_class))
    states = history.share_class(share_class)
    dates = states.index
    nav, gross, hwm = (states[column].to_numpy(float) for column in ('nav', 'gross_nav', 'hwm'))
    crystallisation = states['crystallisation'].to_numpy(bool)
    provision = np.nan_to_num(gross - nav)  # per share
    rate = fee.rate

    rows, flows, fees = [], [], {}
    for lot, row in lots.iterrows():
        start = dates.searchsorted(pd.Timestamp(row['timestamp']), side='left')
        if start >= len(dates):
            continue
        redemption = row.get('redemption', pd.NaT)
        end = dates.searchsorted(pd.Timestamp(redemption), side='left') if pd.notna(redemption) else len(dates)
        shares = float(row['shares'])
        # subscribed at the launch of the class (at its initial price), or after a crystallisation of the same date:
        # no provision left to equalise
        launch = np.isnan(nav[start])
        cap = 0.0 if launch or crystallisation[start] else provision[start]
        base = states['price'].iat[start] if launch or crystallisation[start] else gross[start]
        for k in range(start, min(end + 1, len(dates))):
            if k == start:
                credit, debit = cap, 0.0
            else:
                credit = min(cap, provision[k])
                debit = rate * max(min(gross[k], hwm[k]) - base, 0.0) if not np.isnan(hwm[k]) else 0.0
            price = nav[k] if not np.isnan(nav[k]) else states['price'].iat[k]
            value = shares * (price + credit - debit)
            if k == end:  # redeemed: the credit is paid back, the debit retained
                fees[dates[k]] = fees.get(dates[k], 0.0) + shares * (debit - credit)
                rows.append((dates[k], lot, 0.0, credit, debit, 0.0))
                break
            if crystallisation[k] and k > start:
                converted, redeemed = shares * credit / price, shares * debit / price
                if converted or redeemed:
                    flows.append((dates[k], share_class, converted - redeemed))
                fees[dates[k]] = fees.get(dates[k], 0.0) + shares * (debit - credit)
                shares += converted - redeemed
                cap, base = 0.0, price
            rows.append((dates[k], lot, shares, credit, debit, value))
    frame = pd.DataFrame(rows, columns=['date', 'lot', 'shares', 'credit', 'debit', 'value']).set_index(
        ['date', 'lot'])
    flows = pd.DataFrame(flows, columns=['timestamp', 'share_class', 'delta_shares'])
    return Equalisation(lots=frame, flows=flows, fees=pd.Series(fees, dtype=float).sort_index())
