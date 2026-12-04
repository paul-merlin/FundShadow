"""Checks of the inputs and reconciliation with the official NAV, on a small euro fund."""
import numpy as np
import pandas as pd
import pytest

from fundshadow import ShareClass, run_fund
from fundshadow.checks import check_inputs, reconcile, reconciliation_summary
from fundshadow.portfolio import build_strategy

D = pd.bdate_range('2026-03-02', periods=10)


def inputs():
    a = np.linspace(10.0, 11.8, 10)
    a[4:] /= 2.0  # split 2-for-1, ex on the fifth date: unadjusted closes
    prices = pd.DataFrame({'A': a, 'US1': 100.0}, index=D)
    fx = pd.DataFrame({'EUR': 1.0, 'USD': 0.9}, index=D)
    executions = pd.DataFrame({'timestamp': [D[0], D[3]], 'asset': ['A', 'US1'], 'quantity': [100.0, 10.0],
                               'price': [10.0, 100.0]})
    corporate = pd.DataFrame({'date': [D[4]], 'asset': ['A'], 'shares': [2.0]})
    flows = pd.DataFrame({'timestamp': [D[0]], 'share_class': 'A', 'delta_shares': [100.0]})
    return dict(executions=executions, prices=prices, fx=fx, currencies={'US1': 'USD'}, fund_currency='EUR',
                dates=D, corporate=corporate, flows=flows, share_classes=[ShareClass('A', 'EUR')])


def messages(**changes):
    table = check_inputs(**{**inputs(), **changes})
    return table, ' | '.join(table['message'])


def test_clean_inputs():
    table, _ = messages()
    assert table.empty


def test_errors_with_their_fix():
    base = inputs()
    trades = base['executions']
    table, text = messages(executions=trades.drop(columns='price'))
    assert 'missing columns' in text and table.at[0, 'level'] == 'error'
    _, text = messages(executions=trades.assign(asset=['A', 'XYZ']))
    assert 'assets without prices' in text
    _, text = messages(currencies={'US1': 'JPY'})
    assert "currencies without exchange rates: ['JPY']" in text
    _, text = messages(executions=trades.assign(timestamp=[D[0], D[9] + pd.Timedelta(days=3)]))
    assert 'after the last valuation date' in text
    _, text = messages(executions=trades.assign(timestamp=pd.to_datetime([D[0], D[3]]).tz_localize('Europe/Paris')))
    assert 'time zone' in text
    prices = base['prices'].copy()
    prices.loc[:D[4], 'US1'] = np.nan
    _, text = messages(prices=prices)
    assert 'no price of US1 at its first trade' in text
    _, text = messages(corporate=base['corporate'].assign(ratio=[-2.0]))
    assert 'ratios not positive' in text
    _, text = messages(corporate=base['corporate'].assign(dividend=[1.0], withheld=[1.5]))
    assert 'tax withheld above the dividend' in text
    _, text = messages(corporate=base['corporate'].assign(obtained=[2.0]))
    assert "columns no longer used: ['obtained']" in text
    _, text = messages(flows=base['flows'].assign(share_class='B'))
    assert "unknown share classes: ['B']" in text
    with pytest.raises(ValueError, match='Invalid inputs'):
        check_inputs(**{**base, 'currencies': {'US1': 'JPY'}}, raise_errors=True)


def test_warnings():
    trades = inputs()['executions']
    table, text = messages(executions=trades.assign(timestamp=[D[0] + pd.Timedelta(hours=14), D[3]]))
    assert 'count on the next valuation date' in text and set(table['level']) == {'warning'}
    assert 'normalize' in table.at[0, 'fix']
    _, text = messages(executions=pd.concat([trades, trades.iloc[[0]]], ignore_index=True))
    assert 'duplicated rows' in text
    _, text = messages(flows=inputs()['flows'].assign(timestamp=[D[2]]))
    assert 'the fund starts empty' in text
    _, text = messages(prices=inputs()['prices'].assign(A=np.linspace(10.0, 11.8, 10)))
    assert "events far from the move of the prices: ['A 2026-03-06 (implied ratio 2, prices 0.981)']" in text


def test_reconcile():
    """The official NAV drops by 0.1% against the rebuilt one from Monday 9 March: a charge missing that day. The
    first date is the launch, without a NAV."""
    base = inputs()
    strategy = build_strategy(base['executions'], base['prices'], base['fx'], base['currencies'], 'EUR', D,
                              base['corporate'])
    history = run_fund(strategy, base['flows'], base['share_classes'], base['fx'], 'EUR')
    rebuilt = history.share_class('A')['nav']
    official = rebuilt.copy()
    official[D[5]:] = official[D[5]:] / 1.001
    table = reconcile(history, official).set_index('date')
    assert table.index[0] == D[1]
    assert table.loc[:D[4], 'relative'].abs().max() == pytest.approx(0.0, abs=1e-12)
    assert table.loc[D[5]:, 'relative'].to_numpy() == pytest.approx(0.001)
    table = table.reset_index()
    assert table['beyond'].sum() == 5
    summary = reconciliation_summary(table)
    assert summary.at['A', 'first_beyond'] == D[5]
    assert summary.at['A', 'largest_jumps'][0][0] == '2026-03-09'  # the date the gap enters
    assert len(summary.at['A', 'largest_jumps']) == 1
    by_class = reconcile(history, official.to_frame('A'))
    pd.testing.assert_frame_equal(by_class, table)
