"""Trades executed to absorb investor flows, dilution and implied swing factor (Section 3.3 of the paper)."""
import numpy as np
import pandas as pd

from fundattrib.attribution import holdings


def flow_driven_trades(trades, closes, flows, ratios=None, window=pd.Timedelta(hours=12)):
    """Flow-driven part of the trades executed shortly before a centralisation.

    A trade executed in the window [t - window, t] before a centralisation t (the first one following the trade)
    may implement a conviction or absorb the flow. For each asset, the trades in the direction of the net quantity
    traded over the window absorb the flow pro rata, up to the perfect basket ``flow * w_t / AuM_t`` (Eq. 11,
    ``w_t`` is the position after the trades, ``AuM_t`` the fund value after centralisation); trades in the other
    direction are conviction trades. The flow-driven share of each trade is bounded to [0, 1] (Eq. 12): if the basket
    exceeds the trades, or goes against them, the remainder is netted against the conviction strategy at the close,
    without costs. The flow-driven quantities are transferred to the conviction strategy at the close: their PnL is
    the gap between the close and their net price, and the dilution of a centralisation is minus their PnL.

    The first centralisation (the launch of the fund) and corporate action trades are left aside. FX settlement legs
    are valued at the close and carry no PnL, they are left aside too.

    :param trades: trades of the investment strategy, as for :func:`fundattrib.decompose`. The optional columns
        ``corporate``, ``fx_leg`` (booleans) and ``costs`` (explicit costs) are used when present.
    :param closes: close prices, as for :func:`fundattrib.decompose`
    :param flows: DataFrame indexed by centralisation times (valuation dates) with the columns ``flow`` (net flow in
        the fund currency) and ``aum`` (fund value after centralisation)
    :param window: time between the announcement of the flows and the centralisation
    :return: the trades of the windows, with the centralisation they belong to, the flow-driven quantity
        ``sr_quantity``, its PnL against the close ``sr_pnl`` (costs included, negative for a dilution) and its
        explicit costs ``sr_costs``
    :rtype: pandas.DataFrame
    """
    flows = flows.sort_index()
    centralisations = pd.DatetimeIndex(flows.index[1:])
    missing = centralisations.difference(closes.index)
    if len(missing):
        raise ValueError('Centralisations without valuation: {}'.format(list(missing)))
    positions = holdings(trades, closes, ratios)

    eligible = trades[trades['quantity'] != 0]
    for flag in ('corporate', 'fx_leg'):
        if flag in eligible:
            eligible = eligible[~eligible[flag].astype(bool)]
    # a trade belongs to the first centralisation at or after it, trades of the launch stay conviction trades
    all_centralisations = pd.DatetimeIndex(flows.index)
    timestamps = pd.DatetimeIndex(pd.to_datetime(eligible['timestamp']))
    following = all_centralisations.searchsorted(timestamps, side='left')
    in_window = (following >= 1) & (following < len(all_centralisations))
    in_window[in_window] = (all_centralisations[following[in_window]] - timestamps[in_window]) <= window
    window_trades = eligible[in_window].copy()
    window_trades['centralisation'] = all_centralisations[following[in_window]]

    groups = window_trades.groupby(['centralisation', 'asset'])['quantity']
    net = groups.transform('sum')
    same_direction = window_trades['quantity'] * net > 0
    one_way = window_trades['quantity'].where(same_direction, 0.0).groupby(
        [window_trades['centralisation'], window_trades['asset']]).transform('sum')

    keys = list(zip(window_trades['centralisation'], window_trades['asset']))
    final_position = np.array([positions.at[c, asset] for c, asset in keys])
    close = np.array([closes.at[c, asset] for c, asset in keys])
    flow = flows['flow'].reindex(window_trades['centralisation']).to_numpy()
    aum = flows['aum'].reindex(window_trades['centralisation']).to_numpy()

    # the flow-driven share of a trade is bounded to [0, 1]: flows only bear costs actually paid, the part of the basket
    # that was not executed is netted against conviction trades at the close
    fraction = np.where(same_direction & (one_way != 0),
                        np.clip(flow * final_position / (aum * one_way.where(one_way != 0, 1.0)), 0.0, 1.0), 0.0)
    window_trades['sr_quantity'] = window_trades['quantity'] * fraction
    window_trades['sr_pnl'] = window_trades['sr_quantity'] * (close - window_trades['price'])
    costs = window_trades['costs'] if 'costs' in window_trades else 0.0
    window_trades['sr_costs'] = fraction * costs
    window_trades['flow'], window_trades['aum'] = flow, aum
    return window_trades
