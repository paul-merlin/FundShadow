"""Inventory of the fund: start from an audited inventory instead of the launch of the fund.

Rebuilding a fund from its launch needs every execution, price, flow and corporate action since then. An inventory
is the state of the fund at a valuation date, after the trades and the flows of that date: its positions, and for
each share class its number of shares, its NAV and the state of its performance fee. Starting from the last audited
inventory (the end of the financial year, when the performance fee is crystallised) needs only the data since that
date.

* :func:`inventory_at` gives the inventory computed by the toolbox at a date, to reconcile it with the audited one;
* :func:`opening_executions` turns the positions of an inventory into executions at the inventory date, at the
  inventory price: they bring no execution PnL, and the PnL is measured from the inventory value;
* :func:`fundshadow.fund.run_fund` with ``opening=inventory`` starts the classes from the inventory, on valuation
  dates that begin at the inventory date.

Restarting from the inventory computed at a date gives the same results after that date as the whole history.

Usage::

    inventory = Inventory(date, positions, [ClassInventory('A', shares=1000.0, nav=104.2)])
    executions, overlays = opening_executions(inventory, 'EUR')
    strategy = build_strategy(pd.concat([executions, later_executions]), prices, fx, currencies, 'EUR', dates)
    history = run_fund(strategy, later_flows, classes, fx, 'EUR', opening=inventory)

The executions, flows, charges and corporate actions given with the inventory are those after its date: the flows
and the corporate actions of the inventory date are already in it. The positions are in the units of the strategy,
after the preparation of the instruments (dirty prices of the bonds, ``1 + V / 100`` for the derivatives, index of the
cash accounts), and their price is the value of one unit in the fund currency.

Known limits: the excess of a margin account over the initial margin is not part of the inventory (the futures
module starts its tracking again); a currency account with a zero balance at the inventory date is not known, so the
cash of a corporate action in that currency is converted into the fund currency unless ``corporate_cash='local'``.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fundshadow.attribution import holdings


@dataclass
class ClassInventory:
    """State of a share class in an inventory, in the class currency, after the flows of the inventory date.

    :param shares: number of shares
    :param nav: NAV per share, net of the performance fee provision
    :param provision: performance fee provision of the class (0 just after a crystallisation)
    :param reference: reference NAV per share of the performance fee, grown at the reference indicator up to the date
        (the high-water mark for the method 'hwm'); by default the NAV
    :param reference_date: date at which the reference was set (for its reset after ``reference_years``); by default
        the inventory date
    :param year_start_nav: NAV per share at the start of the financial year (``positive_return``); by default the NAV
    :param indexed: assets of the fictitious fund of the method 'indexed'; by default the assets before the provision
    :param underperformances: underperformances to catch up, ``(age in years, amount)``, oldest first
    :param first_crystallisation: earliest crystallisation date; by default the one of the performance fee, otherwise
        the inventory date
    """
    share_class: str
    shares: float
    nav: float
    provision: float = 0.0
    reference: float = None
    reference_date: pd.Timestamp = None
    year_start_nav: float = None
    indexed: float = None
    underperformances: tuple = ()
    first_crystallisation: pd.Timestamp = None

    def fee_state(self, date, fee):
        """Arguments of :meth:`fundshadow.fees.PerformanceProvision.restore`."""
        first = self.first_crystallisation
        if first is None:
            first = fee.first_crystallisation if fee.first_crystallisation is not None else date
        return dict(provision=self.provision,
                    reference=self.nav if self.reference is None else self.reference,
                    reference_date=date if self.reference_date is None else self.reference_date,
                    year_start_nav=self.nav if self.year_start_nav is None else self.year_start_nav,
                    indexed=self.shares * self.nav + self.provision if self.indexed is None else self.indexed,
                    underperformances=tuple(self.underperformances), first_crystallisation=first)


@dataclass
class Inventory:
    """State of the fund at a valuation date, after its trades and its flows.

    :param date: the valuation date
    :param positions: DataFrame with columns ``asset``, ``quantity`` and ``price`` (value of one unit in the fund
        currency), and optionally ``share_class`` for the positions of the overlay of a class (its currency hedge)
    :param classes: list of :class:`ClassInventory`
    """
    date: pd.Timestamp
    positions: pd.DataFrame
    classes: list = field(default_factory=list)


def opening_executions(inventory, fund_currency):
    """Executions that open the positions of an inventory, at its date and its prices.

    The prices are in the fund currency and the executions settled in it, so they move no currency balance (the
    currency balances are positions of the inventory).

    :return: the executions of the strategy of the fund, and a mapping from share class to the executions of its
        overlay
    """
    positions = inventory.positions
    positions = positions[positions['quantity'] != 0]
    frame = pd.DataFrame({'timestamp': pd.Timestamp(inventory.date), 'asset': positions['asset'].to_numpy(),
                          'quantity': positions['quantity'].to_numpy(float),
                          'price': positions['price'].to_numpy(float), 'settlement_currency': fund_currency,
                          'fx': 1.0})
    if 'share_class' not in positions:
        return frame, {}
    owner = positions['share_class'].to_numpy()
    common = pd.isna(owner)
    overlays = {name: frame[owner == name].reset_index(drop=True) for name in pd.unique(owner[~common])}
    return frame[common].reset_index(drop=True), overlays


def _positions(strategy, date):
    held = holdings(strategy.trades, strategy.closes, strategy.ratios).loc[date]
    held = held[held != 0]
    prices = strategy.closes.ffill().loc[date, held.index]
    return pd.DataFrame({'asset': held.index, 'quantity': held.to_numpy(), 'price': prices.to_numpy(float)})


def inventory_at(history, strategy, date, overlays=None):
    """Inventory computed by the toolbox at a valuation date, after its trades and its flows.

    :param history: result of :func:`fundshadow.fund.run_fund`
    :param strategy: the strategy of the fund given to it
    :param overlays: the overlays given to it, if any
    :rtype: Inventory
    """
    date = pd.Timestamp(date)
    if date not in strategy.dates:
        raise ValueError('{} is not a valuation date'.format(date))
    frames = [_positions(strategy, date)] if not strategy.trades.empty else []
    for name, overlay in (overlays or {}).items():
        if not overlay.trades.empty:
            frames.append(_positions(overlay, date).assign(share_class=name))
    positions = (pd.concat(frames, ignore_index=True) if frames
                 else pd.DataFrame(columns=['asset', 'quantity', 'price']))
    states = history.classes.xs(date, level='date')
    classes = []
    for name, row in states.iterrows():
        if not row['shares']:
            continue
        nav = row['value'] * row['fx'] / row['shares']
        fee = history.fee_states.get((date, name)) if history.fee_states else None
        classes.append(ClassInventory(name, shares=row['shares'], nav=nav, provision=row['provision'] * row['fx'],
                                      **(fee or {})))
    return Inventory(date, positions, classes)


def _check(opening, dates, classes):
    if pd.Timestamp(opening.date) != dates[0]:
        raise ValueError('The valuation dates must start at the date of the inventory')
    unknown = {state.share_class for state in opening.classes} - set(classes)
    if unknown:
        raise ValueError('Unknown share classes in the inventory: {}'.format(sorted(unknown)))
    if any(state.shares <= 0 or not np.isfinite(state.nav) for state in opening.classes):
        raise ValueError('The classes of an inventory have shares and a NAV')
