"""Trades executed to absorb investor flows, dilution and implied swing factor (Section 3.3 of the paper)."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fundshadow.attribution import holdings


def flow_driven_trades(trades, closes, flows, ratios=None, window=pd.Timedelta(hours=5)):
    """Flow-driven part of the trades executed shortly before a centralisation.

    A trade executed in the window [t - window, t] before a centralisation t (the first one following the trade)
    may implement a conviction or absorb the flow. The window never extends beyond the valuation period of the
    centralisation, ``(t_{j-1}, t]``: a trade valued at an earlier valuation date is a conviction trade, whatever
    ``window``. A fund valued every day thus has windows shorter than a day, a fund valued weekly may have windows of
    several days. For each asset, the trades in the direction of the net quantity
    traded over the window absorb the flow pro rata, up to the perfect basket ``flow * w_t / AuM_t`` (Eq. 11,
    ``w_t`` is the position after the trades, ``AuM_t`` the fund value after centralisation); trades in the other
    direction are conviction trades. The flow-driven share of each trade is bounded to [0, 1] (Eq. 12): if the basket
    exceeds the trades, or goes against them, the remainder is netted against the conviction strategy at the close,
    without costs. The flow-driven quantities are transferred to the conviction strategy at the close: their PnL is
    the gap between the close and their net price, and the dilution of a centralisation is minus their PnL.

    The first centralisation (the launch of the fund) and corporate action trades are left aside. FX settlement legs
    are valued at the close and carry no PnL, they are left aside too.

    :param trades: trades of the investment strategy, as for :func:`fundshadow.attribution.decompose`. The optional
        columns ``corporate``, ``fx_leg`` (booleans) and ``costs`` (explicit costs) are used when present.
    :param closes: close prices, as for :func:`fundshadow.attribution.decompose`
    :param flows: DataFrame indexed by centralisation times (valuation dates) with the columns ``flow`` (net flow in
        the fund currency) and ``aum`` (fund value after centralisation)
    :param window: time between the announcement of the flows and the centralisation (5 hours by default), bounded
        by the previous valuation date
    :return: the trades of the windows, with the centralisation they belong to, the flow-driven quantity
        ``sr_quantity``, its PnL against the close ``sr_pnl`` (costs included, negative for a dilution) and its
        explicit costs ``sr_costs``. The settlement legs are valued at the close of the centralisation, the date of
        the trades, so they carry no PnL and ``-sr_pnl`` sums to the dilution of :meth:`FlowSplit.dilution`.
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
    # the window stops at the previous valuation date: a trade of an earlier period is marked to its own close and is
    # a conviction trade, so the flow-driven strategy is empty at every close (Definition 1)
    dates = closes.index
    own_date = dates[np.minimum(dates.searchsorted(timestamps, side='left'), len(dates) - 1)]
    in_window[in_window] = own_date[in_window] == all_centralisations[following[in_window]]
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


@dataclass
class FlowSplit:
    """Partition of the investment strategy by motive (:func:`split_flows`).

    ``flow_driven`` is the subscription-redemption strategy: the flow-driven part of the executions of the windows,
    with their settlement legs, transferred to the conviction strategy at the close. It is empty after each
    centralisation, so its PnL is its execution PnL, minus the dilution. ``conviction`` holds everything else and
    the transfers, so it holds the same positions as the fund. ``window`` is the output of
    :func:`flow_driven_trades`.
    """
    flow_driven: object
    conviction: object
    window: pd.DataFrame

    def dilution(self):
        """Dilution by centralisation, the loss of the flow-driven strategy (positive for a loss of the shareholders
        in place): minus the execution PnL of the flow-driven strategy (Eq. 13), since the window stays within the
        valuation period of the centralisation."""
        trades = self.flow_driven.trades
        return (trades['quantity'] * trades['price']).groupby(trades['centralisation']).sum()


def split_flows(strategy, centralisations, window=pd.Timedelta(hours=5)):
    """Split the investment strategy into a flow-driven and a conviction strategy (Section 3.3).

    Each execution of a window is split into its flow-driven part ``theta * q`` and its conviction part, at the same
    price, with the costs and the settlement leg split in the same proportion. At the close of the centralisation, the
    flow-driven strategy sells its positions to the conviction strategy at the close price, without costs (the
    transfer of a balance in a foreign currency included). The two strategies partition the investment strategy:
    their trades add up to its trades, the transfers cancelling out.

    :param strategy: the investment strategy (:class:`fundshadow.portfolio.Strategy`)
    :param centralisations: flows and AuM after centralisation, see :func:`flow_driven_trades`
    :rtype: FlowSplit
    """
    from fundshadow.portfolio import Strategy

    trades = strategy.trades
    windows = flow_driven_trades(trades, strategy.closes, centralisations, strategy.ratios, window=window)
    windows = windows[windows['sr_quantity'] != 0]
    fraction = pd.Series(0.0, index=trades.index)
    fraction[windows.index] = (windows['sr_quantity'] / windows['quantity']).to_numpy()
    centralisation = pd.Series(pd.NaT, index=trades.index, dtype='datetime64[ns]')
    centralisation[windows.index] = windows['centralisation'].to_numpy()
    if 'execution' in trades:
        # settlement legs follow their execution
        by_execution = pd.DataFrame({'execution': trades['execution'], 'fraction': fraction,
                                     'centralisation': centralisation})[~trades['fx_leg']]
        by_execution = by_execution[by_execution['fraction'] != 0].set_index('execution')
        legs = trades['fx_leg'] & trades['execution'].isin(by_execution.index)
        fraction[legs] = trades.loc[legs, 'execution'].map(by_execution['fraction']).to_numpy()
        centralisation[legs] = trades.loc[legs, 'execution'].map(by_execution['centralisation']).to_numpy()

    split = fraction != 0
    flow_part = trades[split].assign(quantity=trades['quantity'][split] * fraction[split],
                                     costs=trades['costs'][split] * fraction[split], transfer=False,
                                     centralisation=centralisation[split])
    closes = strategy.closes
    j = closes.index.get_indexer(centralisation[split])
    transfer = flow_part.assign(
        timestamp=centralisation[split].to_numpy(), quantity=-flow_part['quantity'],
        price=closes.to_numpy()[j, [closes.columns.get_loc(asset) for asset in flow_part['asset']]],
        costs=0.0, transfer=True)
    conviction = trades.assign(quantity=trades['quantity'] * (1 - fraction), costs=trades['costs'] * (1 - fraction),
                               transfer=False)
    conviction = conviction[conviction['quantity'] != 0]
    received = transfer.assign(quantity=-transfer['quantity']).drop(columns='centralisation')

    def strategy_of(parts):
        frame = pd.concat(parts, ignore_index=True).sort_values('timestamp', kind='stable').reset_index(drop=True)
        return Strategy(frame, strategy.closes, strategy.ratios)

    return FlowSplit(flow_driven=strategy_of([flow_part, transfer]), conviction=strategy_of([conviction, received]),
                     window=windows)
