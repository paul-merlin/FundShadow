"""Custody view: pending trades, failed settlements, settlement exposure and settled cash, by hand."""
import numpy as np
import pandas as pd
import pytest

from fundshadow import ShareClass, run_fund
from fundshadow.custody import custody_view, settlement_dates
from fundshadow.portfolio import build_strategy

DATES = pd.bdate_range('2026-03-02', periods=10)  # Monday 2 to Friday 13 March 2026
D = DATES


def market():
    prices = pd.DataFrame({'A': np.linspace(10.0, 11.8, 10), 'US1': 100.0}, index=DATES)
    fx = pd.DataFrame({'EUR': 1.0, 'USD': 0.9}, index=DATES)
    return prices, fx


def executions():
    """A purchase of 100 A settled on time; a sale of 50 A never delivered by the broker; a purchase of 10 US1 in
    dollars, paid without delivery versus payment, whose securities never come."""
    return pd.DataFrame({
        'timestamp': [D[0], D[3], D[3]], 'asset': ['A', 'A', 'US1'], 'quantity': [100.0, -50.0, 10.0],
        'price': [10.0, 12.0, 100.0], 'market': ['EU', 'EU', 'US'], 'settlement_currency': ['EUR', 'EUR', 'USD'],
        'counterparty': ['B1', 'B2', 'B3'], 'dvp': [True, True, False],
        'settled': [D[2], pd.NaT, pd.NaT], 'delivered': [pd.NaT, pd.NaT, D[4]]})


def test_settlement_dates():
    frame = pd.DataFrame({'timestamp': pd.to_datetime(['2026-03-05', '2026-03-06', '2027-10-08', '2027-10-11']),
                          'asset': 'X', 'market': ['EU', 'US', 'EU', 'EU']})
    # T+2 in Europe until 8 October 2027 (a Friday: settled on Tuesday), T+1 from Monday 11 October; T+1 in the US
    assert settlement_dates(frame).tolist() == pd.to_datetime(['2026-03-09', '2026-03-09', '2027-10-12',
                                                               '2027-10-12']).tolist()
    holidays = {'EU': ['2026-03-09']}
    assert settlement_dates(frame.iloc[:1], holidays=holidays).iloc[0] == pd.Timestamp('2026-03-10')
    with pytest.raises(ValueError, match='No settlement cycle'):
        settlement_dates(frame.assign(market='XX'))


def view(as_of=D[9], with_history=False, flows=None):
    prices, fx = market()
    trades = executions()
    strategy = build_strategy(trades, prices, fx, {'US1': 'USD'}, 'EUR', DATES)
    history = None
    if with_history:
        flows = flows if flows is not None else pd.DataFrame({'timestamp': [D[0]], 'share_class': 'A',
                                                              'delta_shares': [1000.0]})
        history = run_fund(strategy, flows, [ShareClass('A', 'EUR')], fx, 'EUR')
    return strategy, custody_view(trades, strategy, 'EUR', as_of=as_of, history=history, flow_cycle=2)


def test_pending_trades_and_fails():
    _, custody = view()
    pending = custody.pending.set_index(['date', 'execution'])
    # the purchase of A: pending until its settlement on Wednesday, exposed to the rise of A over its price of 10
    assert pending.at[(D[1], 0), 'securities'] == 100.0 and pending.at[(D[1], 0), 'cash'] == -1000.0
    assert pending.at[(D[1], 0), 'exposure'] == pytest.approx(100.0 * (10.2 - 10.0))
    assert (D[2], 0) not in pending.index
    # the sale of A on Thursday 5 March, expected on Monday 9 (T+2), never delivered: late by one business day on
    # Tuesday 10, by four on Friday 13
    assert pending.at[(D[5], 1), 'late'] == 0 and pending.at[(D[6], 1), 'late'] == 1
    assert pending.at[(D[9], 1), 'late'] == 4
    # sold at 12, A at 11.8 at the end: the fund would lose 50 x 0.2 if it had to sell again
    assert pending.at[(D[9], 1), 'exposure'] == pytest.approx(50.0 * (12.0 - 11.8))
    # the dollar purchase, paid on Friday without delivery versus payment: the whole value is at risk
    assert pending.at[(D[3], 2), 'exposure'] == pytest.approx(0.0)  # not paid yet, the price unchanged
    assert pending.at[(D[4], 2), 'exposure'] == pytest.approx(10 * 100.0 * 0.9)
    assert pending.at[(D[4], 2), 'cash'] == 0.0 and pending.at[(D[4], 2), 'securities'] == 10.0
    assert set(custody.fails['execution']) == {1, 2}
    assert custody.exposures.at[D[9], 'B3'] == pytest.approx(900.0)


def test_settled_securities_and_ladder():
    _, custody = view()
    # the sale of 50 A is in the books from Thursday 5, but the 100 A stay at the custodian
    assert custody.securities.at[D[3], 'A'] == pytest.approx(100.0)
    assert custody.securities.at[D[9], 'US1'] == pytest.approx(0.0)
    ladder = custody.ladder(D[3])
    assert ladder.at[pd.Timestamp('2026-03-09'), 'EUR'] == pytest.approx(600.0)
    assert ladder.at[pd.Timestamp('2026-03-06'), 'USD'] == pytest.approx(-1000.0)


def test_projection_without_custody_statements():
    trades = executions().drop(columns=['settled', 'delivered'])
    prices, fx = market()
    strategy = build_strategy(trades, prices, fx, {'US1': 'USD'}, 'EUR', DATES)
    projected = custody_view(trades, strategy, 'EUR')
    assert projected.fails.empty
    assert set(projected.pending.loc[projected.pending['date'] == D[9], 'execution']) == set()


def test_settled_cash():
    flows = pd.DataFrame({'timestamp': [D[0], D[5]], 'share_class': 'A', 'delta_shares': [1000.0, 10.0]})
    strategy, custody = view(with_history=True, flows=flows)
    cash = custody.cash
    # 100,000 subscribed; the purchase of A is paid on Wednesday 4 March
    assert cash.at[D[1], 'EUR'] == pytest.approx(100000.0)
    assert cash.at[D[2], 'EUR'] == pytest.approx(99000.0)
    # the dollars are paid on Friday 6, the sale of A is never paid, the subscription of Monday 9 is settled two
    # business days later
    assert cash.at[D[3], 'USD'] == pytest.approx(0.0) and cash.at[D[4], 'USD'] == pytest.approx(-1000.0)
    assert cash.at[D[5], 'EUR'] == pytest.approx(99000.0) and cash.at[D[6], 'EUR'] == pytest.approx(99000.0)
    subscribed = run_fund(strategy, flows, [ShareClass('A', 'EUR')], market()[1], 'EUR').fund.at[D[5], 'flow']
    assert subscribed > 0
    assert cash.at[D[7], 'EUR'] == pytest.approx(99000.0 + subscribed)
