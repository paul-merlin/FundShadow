"""Open orders and stress tests with the orders they trigger, by hand."""
import numpy as np
import pandas as pd
import pytest

from fundshadow.orders import open_orders, stress_with_orders

T0 = pd.Timestamp('2026-03-02 09:00')


def orders():
    """A stop-loss on A in the order book, a buy limit below the market on A, a stop-loss on B kept by the broker,
    a stop-limit on C, an order half executed and a cancelled one."""
    return pd.DataFrame({
        'order_id': [1, 2, 3, 4, 5, 6],
        'timestamp': [T0] * 6,
        'asset': ['A', 'A', 'B', 'C', 'A', 'A'],
        'quantity': [-100.0, 50.0, -30.0, -40.0, 20.0, -10.0],
        'type': ['stop', 'limit', 'stop', 'stop_limit', 'market', 'stop'],
        'stop_price': [9.0, np.nan, 18.0, 9.0, np.nan, 8.0],
        'limit_price': [np.nan, 8.0, np.nan, 8.5, np.nan, np.nan],
        'held_by': ['exchange', 'exchange', 'broker', 'exchange', 'exchange', 'exchange'],
        'cancelled': [pd.NaT] * 5 + [T0 + pd.Timedelta(hours=1)]})


def test_open_orders():
    executions = pd.DataFrame({'timestamp': [T0 + pd.Timedelta(minutes=5)], 'asset': ['A'], 'quantity': [8.0],
                               'price': [10.0], 'order_id': [5]})
    before = open_orders(orders(), executions, T0)
    assert before['order_id'].tolist() == [1, 2, 3, 4, 5, 6]
    later = open_orders(orders(), executions, T0 + pd.Timedelta(hours=2))
    assert later['order_id'].tolist() == [1, 2, 3, 4, 5]  # order 6 cancelled
    assert later.set_index('order_id').at[5, 'remaining'] == pytest.approx(12.0)
    with pytest.raises(ValueError, match='types'):
        open_orders(orders().assign(type='iceberg'), None, T0)


def test_stress_with_orders():
    """A, B and C fall by 30%, from 10, 20 and 10. Gradually, the stop of A sells 100 at 9 (+200 against holding
    them down to 7), the limit buys 50 at 8 (-50), the stop-limit of C sells 40 at 9 (+80), and the market order
    buys 12 at 7. In a gap, every order executes at 7 and the stop-limit of C not at all, its limit being 8.5."""
    live = open_orders(orders(), None, T0 + pd.Timedelta(hours=2)).assign(remaining=lambda o: o['quantity'])
    live.loc[live['order_id'] == 5, 'remaining'] = 12.0
    positions = pd.Series({'A': 100.0, 'B': 30.0, 'C': 40.0})
    prices = pd.Series({'A': 10.0, 'B': 20.0, 'C': 10.0})

    gradual, fills = stress_with_orders(positions, prices, -0.3, live, gap=False)
    assert gradual.at['A', 'pnl'] == pytest.approx(-300.0)
    assert gradual.at['A', 'pnl_orders'] == pytest.approx(-300.0 + 200.0 - 50.0)
    assert gradual.at['C', 'pnl_orders'] == pytest.approx(-120.0 + 80.0)
    # the stop of B is triggered but kept by the broker: not executed, reported
    assert gradual.at['B', 'pnl_orders'] == pytest.approx(gradual.at['B', 'pnl'])
    assert gradual.at['B', 'untrusted'] == pytest.approx(-30.0)
    assert gradual.at['A', 'executed'] == pytest.approx(-100.0 + 50.0 + 12.0)

    jumped, fills = stress_with_orders(positions, prices, -0.3, live, gap=True)
    assert jumped.at['A', 'pnl_orders'] == pytest.approx(-300.0)  # everything executed at 7
    assert jumped.at['C', 'executed'] == 0.0 and np.isnan(fills[live['order_id'] == 4].iloc[0])
    # a rise of 30%: no stop-loss triggered, the buy limit neither
    up, _ = stress_with_orders(positions, prices, 0.3, live, gap=False)
    assert up.at['A', 'executed'] == pytest.approx(12.0)  # only the market order
