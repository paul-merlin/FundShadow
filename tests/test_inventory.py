"""Restarting a fund from an inventory gives the same results as its whole history."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fundshadow import PerformanceFee, ShareClass, decompose_timeseries, run_fund
from fundshadow.inventory import ClassInventory, Inventory, inventory_at, opening_executions
from fundshadow.portfolio import build_strategy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples'))
import fund_of_funds  # noqa: E402

COLUMNS = ['nav', 'shares', 'value', 'provision', 'crystallised', 'fee', 'management_fee', 'performance_fee',
           'gross_nav', 'hwm']


def restart(data, classes, history, strategy, date, lags=None, currencies=None):
    """The fund rebuilt from its inventory at ``date`` and the data after it."""
    date = pd.Timestamp(date)
    inventory = inventory_at(history, strategy, date)
    executions, _ = opening_executions(inventory, 'EUR')
    later = data['executions'][pd.to_datetime(data['executions']['timestamp']) > date]
    corporate = data['corporate'][pd.to_datetime(data['corporate']['date']) > date]
    flows = data['flows'][pd.to_datetime(data['flows']['timestamp']) > date]
    dates = strategy.dates[strategy.dates >= date]
    rebuilt = build_strategy(pd.concat([executions, later], ignore_index=True), data['prices'], data['fx'],
                             currencies or {}, 'EUR', dates, corporate, lags=lags)
    return rebuilt, run_fund(rebuilt, flows, classes, data['fx'], 'EUR', opening=inventory)


def assert_same(history, rebuilt, date):
    after = history.classes[history.classes.index.get_level_values('date') > pd.Timestamp(date)]
    again = rebuilt.classes.loc[after.index]
    for column in COLUMNS:
        assert np.allclose(again[column].to_numpy(float), after[column].to_numpy(float), rtol=1e-10, atol=1e-6,
                           equal_nan=True), column
    full = history.fund[history.fund.index > pd.Timestamp(date)]
    assert np.allclose(rebuilt.fund.loc[full.index, 'aum'], full['aum'], rtol=1e-10)


@pytest.mark.parametrize('date', ['2022-12-30', '2023-06-15'])
def test_fund_of_funds_from_its_inventory(date):
    """Indexed performance fee with a hurdle, target funds valued with a lag, a dollar fund, ETF dividends: from the
    year end (provision crystallised) and from mid-year (provision carried)."""
    data = fund_of_funds.simulate()
    strategy, history = fund_of_funds.run(data, fund_of_funds.LAGS)
    classes = list(history.share_classes.values())
    currencies = {asset: spec[0] for asset, spec in fund_of_funds.TARGETS.items()}
    rebuilt_strategy, rebuilt = restart(data, classes, history, strategy, date, fund_of_funds.LAGS, currencies)
    assert_same(history, rebuilt, date)
    # the PnL after the inventory date is the PnL of the whole history after that date
    full = decompose_timeseries(strategy.trades, strategy.closes, strategy.ratios)['pnl_total']
    again = decompose_timeseries(rebuilt_strategy.trades, rebuilt_strategy.closes, rebuilt_strategy.ratios)
    assert again['pnl_total'].iloc[-1] == pytest.approx(full.iloc[-1] - full.loc[pd.Timestamp(date)], rel=1e-10)


def synthetic(method, seed=0):
    """One asset, two classes with a performance fee of the given method, flows most days."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range('2021-01-04', '2023-12-29')
    prices = pd.DataFrame({'X': 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(dates))))}, index=dates)
    fx = pd.DataFrame({'EUR': 1.0}, index=dates)
    days = dates[1:][rng.random(len(dates) - 1) < 0.5]
    flows = pd.concat([pd.DataFrame({'timestamp': [dates[0], dates[0]], 'share_class': ['A', 'B'],
                                     'delta_shares': [1000.0, 500.0]}),
                       pd.DataFrame({'timestamp': days, 'share_class': rng.choice(['A', 'B'], len(days)),
                                     'delta_shares': np.round(rng.normal(0, 20, len(days)))})], ignore_index=True)
    flows = flows[flows['delta_shares'] != 0]
    trades = pd.DataFrame({'timestamp': dates[::5], 'asset': 'X', 'quantity': 10.0,
                           'price': prices['X'].iloc[::5].to_numpy()})
    trades.loc[0, 'quantity'] = 1400.0
    data = dict(executions=trades, prices=prices, fx=fx, flows=flows,
                corporate=pd.DataFrame({'date': pd.to_datetime([]), 'asset': [], 'ratio': []}))
    fee = PerformanceFee(0.2, method=method, hurdle=0.02, positive_return=(method == 'reference_nav'))
    classes = [ShareClass('A', 'EUR', fee=0.01, performance_fee=fee), ShareClass('B', 'EUR', fee=0.005)]
    strategy = build_strategy(trades, prices, fx, {}, 'EUR', dates)
    return data, classes, strategy, run_fund(strategy, flows, classes, fx, 'EUR')


@pytest.mark.parametrize('method', ['indexed', 'reference_nav', 'hwm'])
@pytest.mark.parametrize('seed, date', [(0, '2021-12-31'), (0, '2022-12-30'), (0, '2022-08-16'),
                                        (0, '2022-09-14'), (1, '2023-03-02')])
def test_performance_fee_state_is_carried(method, seed, date):
    """Year ends (provision crystallised) and dates within the year; on 14 September 2022 (seed 0) a provision is
    carried by the three methods, on 2 March 2023 (seed 1) also an underperformance to catch up."""
    data, classes, strategy, history = synthetic(method, seed)
    _, rebuilt = restart(data, classes, history, strategy, date)
    assert_same(history, rebuilt, date)
    if (seed, date) == (1, '2023-03-02') and method != 'hwm':
        state = history.fee_states[(pd.Timestamp(date), 'A')]
        assert state['underperformances'] and history.share_class('A').at[pd.Timestamp(date), 'provision'] > 0


def test_an_audited_inventory():
    """An inventory typed by hand: 1,000 shares at a NAV of 104, the high-water mark at 110 set a year before."""
    dates = pd.bdate_range('2023-12-29', '2024-03-29')
    prices = pd.DataFrame({'X': np.linspace(52.0, 60.0, len(dates))}, index=dates)
    fx = pd.DataFrame({'EUR': 1.0}, index=dates)
    positions = pd.DataFrame({'asset': ['X'], 'quantity': [2000.0], 'price': [52.0]})
    inventory = Inventory(dates[0], positions, [ClassInventory('A', shares=1000.0, nav=104.0, reference=110.0,
                                                               reference_date=pd.Timestamp('2022-12-30'))])
    executions, overlays = opening_executions(inventory, 'EUR')
    assert overlays == {}
    strategy = build_strategy(executions, prices, fx, {}, 'EUR', dates)
    fee = PerformanceFee(0.2, method='hwm')
    no_flow = pd.DataFrame({'timestamp': pd.to_datetime([]), 'share_class': [], 'delta_shares': []})
    history = run_fund(strategy, no_flow, [ShareClass('A', 'EUR', performance_fee=fee)], fx, 'EUR', opening=inventory)
    states = history.share_class('A')
    # the cash is the net assets less the positions: 104,000 - 104,000 = 0; at 60 the gross NAV is 120, and the fee
    # is 20% of the gain above the high-water mark of 110
    assert states['nav'].iloc[0] == pytest.approx(104.0)
    assert states['gross_nav'].iloc[-1] == pytest.approx(120.0)
    assert states['provision'].iloc[-1] == pytest.approx(0.2 * (120.0 - 110.0) * 1000)
    with pytest.raises(ValueError, match='start at the date of the inventory'):
        run_fund(build_strategy(executions, prices, fx, {}, 'EUR', dates[1:].union(dates[:1])[1:]), no_flow,
                 [ShareClass('A', 'EUR')], fx, 'EUR', opening=inventory)
