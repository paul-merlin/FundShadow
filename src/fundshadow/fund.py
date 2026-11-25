"""Liability side of the fund: share classes, fees, centralisations and NAV (Section 2.2 of the paper).

At each valuation date ``t_j``, in this order:

1. the gross value of the fund is ``A_j = V_{j-1} + PnL_j``, where ``PnL_j`` is the PnL of the investment strategy over
   the period (the cash account bears no interest);
2. each class bears its own provisions: a management fee at the annual rate ``f`` accrued on the value of the class
   after the previous centralisation, compounded over calendar days,
   ``tau_{c,j} = V_{c,j-1} (1 - (1 - f) ** (days / 365))``, plus the change of its performance fee provision, if
   any (:mod:`fundshadow.fees`), recomputed on the assets of the class net of the management fee;
3. the NAV of the class is ``(o_{c,j-1} A_j - tau_{c,j}) X / N_{c,j-1}`` (Eq. 5), ``X`` being the price of one unit of
   the fund currency in the class currency;
4. the orders are executed at that NAV (or at the NAV given with the flows, when reconciling with official NAVs),
   which creates or cancels shares (Eq. 6), and the ownership ratios ``o_{c,j} = V_{c,j} / V_j`` are updated (Eq. 4).

The fund is launched at the first valuation date by the first subscriptions, at the initial price of the classes:
its value is the amount subscribed, and the PnL of the trades of the launch date is booked in the first period.
A class launched later starts at its initial price too.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fundshadow.attribution import decompose_timeseries, holdings
from fundshadow.fees import PerformanceFee, PerformanceProvision
from fundshadow.inventory import _check as _check_inventory


@dataclass
class ShareClass:
    """A share class: its currency, its annual management fee (0.007 for 0.70%), its initial price and its
    performance fee (:class:`fundshadow.fees.PerformanceFee`, None for none)."""
    name: str
    currency: str
    fee: float = 0.0
    initial_price: float = 100.0
    performance_fee: PerformanceFee = None


@dataclass
class FundHistory:
    """Result of :func:`fundshadow.fund.run_fund`.

    ``fund`` is indexed by valuation date with the columns ``pnl`` (PnL of the strategy and of the overlays over
    the period), ``gross`` (``A_j``), ``fees``, ``flow`` (net flow in the fund currency), ``aum`` (``V_j``, after
    centralisation) and ``overlay_value`` (value of the positions of the overlays).
    ``classes`` has a (date, class) index with the columns ``overlay`` (PnL of the strategy of the class alone,
    such as its currency hedge, fund currency), ``overlay_value`` (value of its positions), ``fee`` (the charge of
    the period, fund currency: the ``management_fee``, plus the ``performance_fee``, change of the performance fee
    provision, negative when it is reversed, plus the observed ``charges``), ``provision`` (performance fee
    provision after the flows), ``crystallised`` (performance fee acquired by the management company at the date, at
    the end of a financial year or on redemptions), ``nav`` (Eq. 5, before the flows, in the class currency),
    ``price`` (price at which the orders are executed), ``delta_shares``, ``flow`` (fund currency),
    ``shares`` (after centralisation), ``value`` (after centralisation, fund currency), ``ownership``, ``fx``
    (price of one unit of the fund currency in the class currency) and, per share in the class currency before the
    flows, ``gross_nav`` (the NAV before the performance fee provision), ``hwm`` (the high-water mark grown at the
    reference indicator, for the method 'hwm') and ``crystallisation`` (True when the provision is crystallised at
    the date, the end of a financial year).
    ``fee_states`` maps ``(date, class)`` to the state of the performance fee after the flows of the date
    (:meth:`fundshadow.fees.PerformanceProvision.snapshot`), for :func:`fundshadow.inventory.inventory_at`.
    """
    fund: pd.DataFrame
    classes: pd.DataFrame
    share_classes: dict = field(default_factory=dict)
    fee_states: dict = field(default_factory=dict)

    def share_class(self, name):
        return self.classes.xs(name, level='share_class')

    def centralisations(self, share_class=None):
        """Flows and AuM after centralisation at each date with a flow, as expected by
        :func:`fundshadow.flows.flow_driven_trades` (the first row is the launch).

        Without ``share_class``, for the strategy of the fund: the AuM are the common assets, the net assets less the
        value of the positions of the overlays, which are not invested in the strategy. With ``share_class``, for the
        overlay of that class: its flows and its value."""
        if share_class is None:
            flows = self.fund[['flow', 'aum']].assign(aum=self.fund['aum'] - self.fund['overlay_value'])
        else:
            flows = self.share_class(share_class)[['flow', 'value']].rename(columns={'value': 'aum'})
        return flows[flows['flow'] != 0]


def valuation_dates(days, frequency='D'):
    """Valuation dates of a fund among the business days ``days``.

    :param frequency: 'D' every business day, 'W' the last business day of each week ending on Friday ('W-THU'...
        for another day), 'M' the last business day of each month
    :return: the valuation dates, the first business day included (the launch date)

    The fees are provisioned at each valuation date, over the calendar days since the previous one, whatever the
    frequency.
    """
    days = pd.DatetimeIndex(days).unique().sort_values()
    if frequency == 'D':
        return days
    if frequency == 'W':
        frequency = 'W-FRI'
    last = pd.Series(days, index=days).groupby(days.to_period(frequency)).max()
    return pd.DatetimeIndex(last.to_numpy()).union(days[:1])


NO_ORDER = {'delta_shares': 0.0, 'amount': np.nan, 'subscribed': 0.0, 'redeemed': 0.0, 'subscribed_amount': np.nan}


def _class_fx(fx, dates, fund_currency, currency):
    rates = fx.reindex(fx.index.union(dates)).ffill().reindex(dates)
    return (rates[fund_currency] / rates[currency]).to_numpy()


def _period_pnl(strategy, dates):
    """PnL of a strategy over each period, the trades of the first date belonging to the first period."""
    if not strategy.dates.equals(dates):
        raise ValueError('The strategies of the fund must have the same valuation dates')
    if strategy.trades.empty:
        return np.zeros(len(dates))
    pnl = decompose_timeseries(strategy.trades, strategy.closes, strategy.ratios)['pnl_total']
    pnl = pnl.reindex(dates).fillna(0.0).to_numpy()
    period_pnl = np.diff(pnl, prepend=0.0)
    period_pnl[0] = 0.0
    if len(dates) > 1:
        period_pnl[1] = pnl[1]  # the trades of the launch date belong to the first period
    return period_pnl


def _open_value(strategy, dates):
    """Value of the positions of a strategy at each valuation date, in the fund currency."""
    if strategy.trades.empty:
        return np.zeros(len(dates))
    held = holdings(strategy.trades, strategy.closes, strategy.ratios)
    return (held * strategy.closes[held.columns]).sum(axis=1).reindex(dates).fillna(0.0).to_numpy()


def run_fund(strategy, flows, share_classes, fx, fund_currency, charges=None, overlays=None, opening=None):
    """Value the fund and its share classes at every valuation date of the strategy.

    :param strategy: investment strategy of the fund (:class:`fundshadow.portfolio.Strategy`)
    :param flows: DataFrame with columns ``timestamp``, ``share_class``, ``delta_shares`` (shares created, negative
        for a redemption; give subscriptions and redemptions of the same date on separate rows for the gross flows
        of the performance fees) and optionally ``nav``, the price of the orders in the class currency. Without it,
        orders are executed at the rebuilt NAV. A flow belongs to the first valuation date at or after its timestamp.
    :param share_classes: list of :class:`ShareClass`
    :param charges: other charges of the classes, observed rather than modelled (fees actually provisioned by the
        fund, rebates, interest...), as a DataFrame with columns ``timestamp``, ``share_class`` and ``amount`` (fund
        currency, positive for a cost, negative for an income), booked at the first valuation date at or after their
        timestamp, before the flows. They are in the ``fee`` column, and in its own ``charges`` column.
    :param overlays: strategies of single share classes, as a mapping from class to
        :class:`fundshadow.portfolio.Strategy` on the same valuation dates: the currency hedge of a hedged class,
        whose PnL is borne by that class only (column ``overlay``), the other PnL of the fund being shared by the
        classes in proportion to their value.
    :param opening: an inventory (:class:`fundshadow.inventory.Inventory`) at the first valuation date, from which
        the classes start instead of a launch: the flows, the charges and the trades of that date are in the
        inventory, and those given are after it (see :mod:`fundshadow.inventory`)
    :rtype: FundHistory
    """
    dates = strategy.dates
    classes = {share_class.name: share_class for share_class in share_classes}
    unknown = set(flows['share_class']) - set(classes)
    if unknown:
        raise ValueError('Unknown share classes: {}'.format(sorted(unknown)))
    j = dates.searchsorted(pd.to_datetime(flows['timestamp']), side='left')
    if (j == len(dates)).any():
        raise ValueError('Some flows happen after the last valuation date')
    if opening is not None:
        _check_inventory(opening, dates, classes)
        if (j == 0).any():
            raise ValueError('The flows of the date of the inventory are already in it')
    elif len(j) == 0 or j.min() != 0:
        raise ValueError('The fund must be launched by a subscription at the first valuation date')
    # amount paid in the class currency when the price of the orders is given, NaN otherwise
    orders = flows.assign(j=j, amount=flows['delta_shares'] * flows['nav'] if 'nav' in flows else np.nan,
                          subscribed=flows['delta_shares'].clip(lower=0.0),
                          subscribed_amount=flows['delta_shares'].clip(lower=0.0) * flows['nav'] if 'nav' in flows
                          else np.nan,
                          redeemed=-flows['delta_shares'].clip(upper=0.0))
    orders = orders.groupby(['j', 'share_class']).agg(delta_shares=('delta_shares', 'sum'),
                                                      subscribed=('subscribed', 'sum'), redeemed=('redeemed', 'sum'),
                                                      subscribed_amount=('subscribed_amount',
                                                                         lambda x: x.sum(min_count=1)),
                                                      amount=('amount', lambda x: x.sum(min_count=1)))
    orders = orders.to_dict('index')
    other = {}
    if charges is not None and len(charges):
        unknown = set(charges['share_class']) - set(classes)
        if unknown:
            raise ValueError('Unknown share classes: {}'.format(sorted(unknown)))
        k = np.minimum(dates.searchsorted(pd.to_datetime(charges['timestamp']), side='left'), len(dates) - 1)
        other = charges.assign(k=k).groupby(['k', 'share_class'])['amount'].sum().to_dict()

    period_pnl = _period_pnl(strategy, dates)
    unknown = set(overlays or {}) - set(classes)
    if unknown:
        raise ValueError('Overlays of unknown share classes: {}'.format(sorted(unknown)))
    overlay_pnl = {name: _period_pnl(overlay, dates) for name, overlay in (overlays or {}).items()}
    overlay_value = {name: _open_value(overlay, dates) for name, overlay in (overlays or {}).items()}
    days = np.diff(dates.to_numpy().astype('datetime64[D]')).astype(float)

    names = list(classes)
    rates = {name: _class_fx(fx, dates, fund_currency, classes[name].currency) for name in names}
    performance = {name: PerformanceProvision(classes[name].performance_fee, dates) for name in names
                   if classes[name].performance_fee is not None}
    carried = dict.fromkeys(names, 0.0)  # performance fee provision after the previous centralisation
    value = dict.fromkeys(names, 0.0)
    shares = dict.fromkeys(names, 0.0)
    ownership = dict.fromkeys(names, 0.0)
    aum = 0.0
    fund_rows, class_rows, fee_states = [], [], {}
    if opening is not None:
        for state in opening.classes:
            name, x = state.share_class, rates[state.share_class][0]
            shares[name], value[name], carried[name] = state.shares, state.shares * state.nav / x, state.provision / x
            if name in performance:
                performance[name].restore(**state.fee_state(dates[0], classes[name].performance_fee))
        aum = sum(value.values())
        ownership = {name: value[name] / aum for name in names}
    for k, date in enumerate(dates):
        if opening is not None and k == 0:
            # the inventory: the classes are launched at their NAV, with their provision
            for name in names:
                state, x = performance.get(name), rates[name][0]
                nav = value[name] * x / shares[name] if shares[name] else np.nan
                gross_nav = (value[name] + carried[name]) * x / shares[name] if shares[name] else np.nan
                hwm = (state.reference * state.reference_growth if state and state.launched and
                       state.fee.method == 'hwm' else np.nan)
                held_overlay = overlay_value[name][0] if name in overlay_value else 0.0
                class_rows.append((date, name, 0.0, held_overlay, 0.0, 0.0, 0.0, 0.0, carried[name], 0.0, nav, nav,
                                   shares[name], value[name], shares[name], value[name], x, gross_nav, hwm, False))
                if state:
                    fee_states[(date, name)] = state.snapshot()
            fund_rows.append((date, 0.0, aum, 0.0, aum, aum, sum(values[0] for values in overlay_value.values())))
            continue
        gross = aum + period_pnl[k]
        overlay_total = 0.0
        fees, flow_total = 0.0, 0.0
        for name in names:
            share_class = classes[name]
            x = rates[name][k]
            management = value[name] * (1.0 - (1.0 - share_class.fee) ** (days[k - 1] / 365.0)) if k > 0 else 0.0
            overlay = overlay_pnl[name][k] if name in overlay_pnl else 0.0
            overlay_total += overlay
            gross_class = ownership[name] * gross + overlay - management + carried[name]
            state = performance.get(name)
            provision = state.accrue(k, gross_class * x, shares[name]) / x if state else 0.0
            charge = other.get((k, name), 0.0)
            performance_fee = provision - carried[name]
            fee = management + performance_fee + charge
            before = gross_class - provision - charge
            nav = before * x / shares[name] if shares[name] else np.nan
            # per share, before the flows: the NAV before the performance fee provision, the high-water mark grown at
            # the reference indicator ('hwm'), and whether the provision is crystallised at the date
            gross_nav = ((gross_class - charge) * x / shares[name]) if shares[name] else np.nan
            hwm = (state.reference * state.reference_growth if state and state.launched and
                   state.fee.method == 'hwm' else np.nan)
            crystallisation = bool(state and state.launched and shares[name] and state.year_end[k]
                                   and date >= state.first)
            # with equalisation, subscriptions pay the NAV before the provision (after a crystallisation, the NAV)
            entry = nav
            if state and state.fee.equalisation and shares[name] and not crystallisation:
                entry = gross_nav
            order = orders.get((k, name), NO_ORDER)
            delta, amount = order['delta_shares'], order['amount']
            if np.isnan(amount):
                if not shares[name]:
                    amount = delta * share_class.initial_price if delta else 0.0
                else:
                    amount = order['subscribed'] * entry - order['redeemed'] * nav
            price = amount / delta if delta else np.nan
            if state:
                # price of the subscriptions: the given NAV, otherwise the rebuilt one
                subscription_price = order['subscribed_amount'] / order['subscribed'] if order['subscribed'] else 0.0
                if np.isnan(subscription_price):
                    subscription_price = entry if shares[name] else share_class.initial_price
                crystallised = state.settle(k, gross_class * x, provision * x, shares[name], order['subscribed'],
                                            order['redeemed'], subscription_price) / x
            else:
                crystallised = 0.0
            carried[name] = state.provision / x if state else 0.0
            if state:
                fee_states[(date, name)] = state.snapshot()
            flow = amount / x
            value[name] = before + flow
            shares[name] += delta
            fees += fee
            flow_total += flow
            held_overlay = overlay_value[name][k] if name in overlay_value else 0.0
            class_rows.append((date, name, overlay, held_overlay, fee, management, performance_fee, charge,
                               carried[name], crystallised, nav, price, delta, flow, shares[name], value[name], x,
                               gross_nav, hwm, crystallisation))
        gross += overlay_total
        aum = gross - fees + flow_total
        for name in names:
            ownership[name] = value[name] / aum if aum else 0.0
        fund_rows.append((date, period_pnl[k] + overlay_total, gross, fees, flow_total, aum,
                          sum(values[k] for values in overlay_value.values())))

    fund = pd.DataFrame(fund_rows, columns=['date', 'pnl', 'gross', 'fees', 'flow', 'aum', 'overlay_value']
                        ).set_index('date')
    history = pd.DataFrame(class_rows, columns=['date', 'share_class', 'overlay', 'overlay_value', 'fee',
                                                'management_fee', 'performance_fee', 'charges', 'provision',
                                                'crystallised', 'nav', 'price', 'delta_shares', 'flow', 'shares',
                                                'value', 'fx', 'gross_nav', 'hwm', 'crystallisation']
                           ).set_index(['date', 'share_class'])
    history['ownership'] = history['value'] / fund['aum'].reindex(history.index.get_level_values('date')).to_numpy()
    return FundHistory(fund=fund, classes=history, share_classes=classes, fee_states=fee_states)
