"""Order view: the orders placed and not executed yet, and what they do in a stress test.

The strategy holds what was executed. The orders still open change what the fund will hold if the market moves: a
stop-loss sells a position that falls, a buy limit order buys more of it. A stress test that ignores them is wrong
both ways, and so is one that trusts a stop that is not in the order book of the exchange: a stop kept by the broker
or in the order management system of the manager is an intention, executed at the discretion of whoever holds it.

Orders are a DataFrame with the columns:

* ``order_id``, ``timestamp`` (placed), ``asset``, ``quantity`` (positive for a buy);
* ``type``: ``'market'``, ``'limit'``, ``'stop'`` or ``'stop_limit'``; ``limit_price`` and ``stop_price`` in the
  local currency of the asset;
* ``held_by``: where the order rests, ``'exchange'`` (in the order book, confirmed by the broker), ``'broker'``
  (held by the broker, not in the book) or ``'internal'`` (not sent);
* optionally ``cancelled`` and ``expiry`` (timestamps, NaT if none).

The executions of an order carry its ``order_id``: the order is open for its quantity not executed yet.

* :func:`open_orders` gives the orders open at a time, with their remaining quantity;
* :func:`stress_with_orders` applies a price shock to the positions with the open orders that it triggers. A shock
  that moves the price gradually executes the orders at their price; a gap executes the stops at the shocked price,
  and a stop-limit not at all when the price gaps beyond its limit. Only the orders held by the exchange are executed
  by default; the others are reported apart.
"""
import numpy as np
import pandas as pd

TYPES = ('market', 'limit', 'stop', 'stop_limit')
HOLDERS = ('exchange', 'broker', 'internal')


def open_orders(orders, executions, time):
    """Orders open at ``time``: placed before, neither cancelled nor expired, and not entirely executed.

    :param executions: executions with a column ``order_id`` (the others are ignored)
    :return: the open orders with a column ``remaining`` (quantity not executed yet, of the sign of the order)
    """
    time = pd.Timestamp(time)
    unknown = set(orders['type']) - set(TYPES)
    if unknown:
        raise ValueError('Unknown order types: {}'.format(sorted(unknown)))
    held_by = orders['held_by'] if 'held_by' in orders else pd.Series('exchange', index=orders.index)
    unknown = set(held_by) - set(HOLDERS)
    if unknown:
        raise ValueError('Unknown order holders: {}'.format(sorted(unknown)))
    live = pd.to_datetime(orders['timestamp']) <= time
    for column in ('cancelled', 'expiry'):
        if column in orders:
            end = pd.to_datetime(orders[column])
            live &= end.isna() | (end > time)
    filled = pd.Series(0.0, index=orders.index)
    if executions is not None and 'order_id' in executions and len(executions):
        done = executions[pd.to_datetime(executions['timestamp']) <= time]
        by_order = done.groupby('order_id')['quantity'].sum()
        filled = orders['order_id'].map(by_order).fillna(0.0)
    remaining = orders['quantity'].astype(float) - filled
    live &= remaining * orders['quantity'] > 0
    return orders[live].assign(held_by=held_by[live], remaining=remaining[live])


def _fill(order, before, after, gap):
    """Price at which a triggered order executes when the price moves from ``before`` to ``after``, NaN if not."""
    kind, buy = order['type'], order['remaining'] > 0
    limit, stop = order.get('limit_price', np.nan), order.get('stop_price', np.nan)
    if kind == 'market':
        return after
    if kind == 'limit':
        crossed = after <= limit if buy else after >= limit
        if not crossed or (before <= limit if buy else before >= limit):
            return np.nan if not crossed else before  # a marketable limit executes at once
        return after if gap else limit
    crossed = after >= stop if buy else after <= stop
    if not crossed:
        return np.nan
    if kind == 'stop':
        return after if gap else stop
    # stop-limit: once triggered, a limit order at its limit price
    if not gap:
        return stop if (stop <= limit if buy else stop >= limit) else np.nan
    return after if (after <= limit if buy else after >= limit) else np.nan


def stress_with_orders(positions, prices, shocks, orders, gap=True, trusted=('exchange',)):
    """PnL of a price shock with and without the open orders it triggers.

    :param positions: quantity held by asset (Series)
    :param prices: price before the shock by asset, in the currency of the orders (Series)
    :param shocks: relative price change by asset (Series), or one change for all
    :param orders: open orders, as returned by :func:`open_orders`
    :param gap: True when the price jumps (a gap at the opening, a halt): stops execute at the shocked price
    :param trusted: holders whose orders are executed; the others are listed but not executed
    :return: by asset, ``position``, ``price``, ``shocked``, ``pnl`` (without the orders), ``pnl_orders`` (with the
        orders executed), ``executed`` (quantity executed), ``untrusted`` (quantity of the triggered orders not held
        by a trusted holder); and by order, the price at which it executes (NaN if not triggered)
    """
    positions = positions.astype(float)
    prices = prices.reindex(positions.index.union(orders['asset'].unique())).astype(float)
    if np.isscalar(shocks):
        shocks = pd.Series(float(shocks), index=prices.index)
    shocked = prices * (1.0 + shocks.reindex(prices.index).fillna(0.0))
    fills = pd.Series([_fill(order, prices[order['asset']], shocked[order['asset']], gap)
                       for _, order in orders.iterrows()], index=orders.index, dtype=float)
    triggered = fills.notna()
    trusted_order = orders['held_by'].isin(trusted)
    done = orders[triggered & trusted_order]
    executed = done.groupby('asset')['remaining'].sum()
    # an order executed at f, the price then reaching the shocked price: q (shocked - f) besides the position
    effect = (done['remaining'] * (shocked[done['asset']].to_numpy() - fills[done.index])).groupby(done['asset']).sum()
    untrusted = orders[triggered & ~trusted_order].groupby('asset')['remaining'].sum()
    held = positions.reindex(prices.index).fillna(0.0)
    pnl = held * (shocked - prices)
    table = pd.DataFrame({'position': held, 'price': prices, 'shocked': shocked, 'pnl': pnl,
                          'pnl_orders': pnl + effect.reindex(prices.index).fillna(0.0),
                          'executed': executed.reindex(prices.index).fillna(0.0),
                          'untrusted': untrusted.reindex(prices.index).fillna(0.0)})
    return table, fills
