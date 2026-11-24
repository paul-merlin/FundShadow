"""Investor-level attribution: the share-portfolio (Section 3.2 of the paper).

A share of class ``c`` owns the fraction ``o_sigma_j = o_{c,j} / N_{c,j}`` of the fund (Eq. 9), constant between two
centralisations. Any strategy of the fund is transposed into a strategy of the share-portfolio:

* each trade of valuation period ``j`` is scaled by ``o_sigma_{j-1}``, the fraction known when it is executed, at the
  same price (the trades of the launch date by ``o_sigma_0``);
* at each centralisation that changes the fraction, the share-portfolio trades the basket
  ``w_{i,j} (o_sigma_j - o_sigma_{j-1})`` at the close, so that it holds ``o_sigma_j w_{i,j}`` of each position.
  These basket trades carry no execution PnL but change the exposure of the share.

The PnL of the transposed strategies of any partition of the fund strategy add up to the change of NAV of the share,
plus the fees charged to the share (Proposition 3). A share of a class with an overlay also holds ``1 / N_{c,j}`` of
the overlay (:func:`overlay_fraction`).
"""
import numpy as np
import pandas as pd

from fundshadow.attribution import holdings
from fundshadow.portfolio import Strategy


def share_fraction(history, share_class, shares_held=1.0):
    """Fraction of the fund owned by ``shares_held`` shares of the class after each centralisation."""
    states = history.share_class(share_class)
    fraction = shares_held * states['ownership'] / states['shares']
    return fraction.where(states['shares'] != 0, 0.0)


def overlay_fraction(history, share_class, shares_held=1.0):
    """Fraction of the overlay of the class (its currency hedge, see :func:`fundshadow.fund.run_fund`) owned by
    ``shares_held`` shares after each centralisation: the overlay belongs to the class alone. With it, the
    share-portfolio of a hedged class is the transposed strategy of the fund plus the transposed overlay."""
    shares = history.share_class(share_class)['shares']
    return (shares_held / shares).where(shares != 0, 0.0)


def share_fees(history, share_class, shares_held=1.0, component='fee'):
    """Fees charged to ``shares_held`` shares of the class at each valuation date, in the fund currency.

    :param component: 'fee' (all the fees), 'management_fee' or 'performance_fee' (change of the performance fee
        provision)
    """
    states = history.share_class(share_class)
    return shares_held * states[component] / states['shares'].shift(1)


def transpose(strategy, fraction, tolerance=1e-14):
    """Strategy of the share-portfolio from a strategy of the fund.

    :param strategy: the strategy to transpose, the whole investment strategy or any sub-strategy
    :param fraction: fraction of the fund owned by the share after each centralisation (:func:`share_fraction`)
    :return: the transposed strategy, whose trades carry a boolean column ``basket``

    The baskets of a sub-strategy are made of its own positions: the share-portfolio holds ``o_sigma_j`` of the
    positions of each sub-strategy, so the transposed sub-strategies partition the transposed fund strategy, and the
    transposition commutes with any partition.
    """
    dates = strategy.dates
    fraction = fraction.reindex(dates).fillna(0.0).to_numpy()
    trades = strategy.trades
    j = dates.searchsorted(pd.DatetimeIndex(trades['timestamp']), side='left')
    scale = fraction[np.maximum(j - 1, 0)]
    scaled = trades.assign(quantity=trades['quantity'] * scale, costs=trades['costs'] * scale, basket=False)

    positions = holdings(trades, strategy.closes, strategy.ratios)
    change = np.diff(fraction, prepend=fraction[0])
    rows = np.flatnonzero(np.abs(change) > tolerance * np.abs(fraction).max())
    baskets = []
    if len(rows):
        held = positions.iloc[rows]
        closes = strategy.closes[positions.columns].iloc[rows]
        stacked = held.mul(change[rows], axis=0).stack()
        stacked = stacked[stacked != 0]
        prices = closes.stack().reindex(stacked.index)
        baskets = pd.DataFrame({
            'timestamp': stacked.index.get_level_values(0), 'asset': stacked.index.get_level_values(1),
            'quantity': stacked.to_numpy(), 'price': prices.to_numpy(), 'costs': 0.0, 'corporate': False,
            'fx_leg': False, 'basket': True})
        scaled = pd.concat([scaled, baskets], ignore_index=True)
    scaled = scaled.sort_values('timestamp', kind='stable').reset_index(drop=True)
    return Strategy(scaled, strategy.closes, strategy.ratios)
