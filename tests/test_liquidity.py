"""Liquidity of the assets, by hand. Selling starts on Friday 6 March 2026, the day after Thursday 5."""
import numpy as np
import pandas as pd
import pytest

from fundshadow.liquidity import (combine, liquidation_days, liquidation_schedule, liquidity_profile,
                                  observed_participation)
from fundshadow.target_funds import FundTerms, redemption_ladder

T = pd.Timestamp
DATE = T('2026-03-05')


def portfolio():
    """1,000 A at 10 and 300 B at 20, both trading 1,000 shares a day; 50 C without a volume."""
    positions = pd.Series({'A': 1000.0, 'B': 300.0, 'C': 50.0})
    prices = pd.Series({'A': 10.0, 'B': 20.0, 'C': 5.0})
    adv = pd.Series({'A': 1000.0, 'B': 1000.0})
    return positions, prices, adv


def test_liquidation_days():
    positions, _, adv = portfolio()
    days = liquidation_days(positions, adv)  # 200 shares a day
    assert days['A'] == pytest.approx(5.0) and days['B'] == pytest.approx(1.5) and np.isnan(days['C'])
    assert liquidation_days(positions, adv, stress=0.5)['A'] == pytest.approx(10.0)
    assert liquidation_days(positions, adv, participation=pd.Series({'A': 0.1, 'B': 0.2}))['A'] == 10.0


def test_fastest_and_pro_rata():
    positions, prices, adv = portfolio()
    fastest = liquidation_schedule(positions, prices, adv, DATE)
    days = pd.to_datetime(['2026-03-06', '2026-03-09', '2026-03-10', '2026-03-11', '2026-03-12'])
    assert fastest.index.tolist() == days.tolist()
    assert fastest['A'].tolist() == pytest.approx([2000.0] * 5)
    assert fastest['B'].tolist() == pytest.approx([4000.0, 2000.0, 0, 0, 0])  # 200 then 100 shares
    assert 'C' not in fastest
    # pro rata: 20% of every position a day, the pace of A
    pro_rata = liquidation_schedule(positions, prices, adv, DATE, method='pro_rata')
    assert pro_rata['B'].tolist() == pytest.approx([1200.0] * 5)
    costly = liquidation_schedule(positions, prices, adv, DATE, costs=0.01)
    assert costly.to_numpy().sum() == pytest.approx(0.99 * 16000.0)
    # a short position is bought back: cash out
    short = liquidation_schedule(pd.Series({'A': -400.0}), prices, adv, DATE)
    assert short['A'].tolist() == pytest.approx([-2000.0, -2000.0])
    # a holiday on Monday 9, and a horizon too short
    assert liquidation_schedule(positions, prices, adv, DATE, holidays=['2026-03-09']).index[1] == T('2026-03-10')
    cut = liquidation_schedule(positions, prices, adv, DATE, max_days=3)
    assert pd.isna(cut.index[-1]) and cut['A'].iloc[-1] == pytest.approx(4000.0)


def test_profile_and_target_funds():
    positions, prices, adv = portfolio()
    schedule = liquidation_schedule(positions, prices, adv, DATE)
    profile = liquidity_profile(schedule, DATE)
    # Friday 6 is one day after Thursday 5; the rest is sold by Thursday 12, seven days after
    assert profile.at['1', 'value'] == pytest.approx(6000.0) and profile.at['2-7', 'value'] == pytest.approx(10000.0)
    assert profile['cumulative'].iloc[-1] == pytest.approx(1.0)
    assert list(profile.index) == ['1', '2-7', '8-30', '31-90', '91-180', '181-365', '>365', 'unknown']
    assert liquidity_profile(schedule, DATE, total=20000.0).at['1', 'share'] == pytest.approx(0.3)
    # a monthly target fund with a side pocket of 10% and its release unknown, beside the shares
    ladder = redemption_ladder(pd.Series({'F': 100.0}), pd.Series({'F': 40.0}),
                               {'F': FundTerms(frequency='BME', redemption_settlement=5, side_pocket=0.1)},
                               DATE)
    whole = combine(schedule, ladder)
    assert whole.at[T('2026-04-07'), 'F'] == pytest.approx(3600.0)  # NAV of 31 March, paid five business days after
    profile = liquidity_profile(whole, DATE)
    assert profile.at['31-90', 'value'] == pytest.approx(3600.0)
    assert profile.at['unknown', 'value'] == pytest.approx(400.0)


def test_observed_participation():
    executions = pd.DataFrame({'timestamp': [T('2026-03-02 10:00'), T('2026-03-02 15:00'), T('2026-03-03 10:00')],
                               'asset': ['A', 'A', 'B'], 'quantity': [100.0, -50.0, 30.0]})
    volumes = pd.DataFrame({'A': [1000.0, 800.0], 'B': [600.0, 300.0]}, index=pd.to_datetime(['2026-03-02',
                                                                                               '2026-03-03']))
    observed = observed_participation(executions, volumes).set_index(['date', 'asset'])
    assert observed.at[(T('2026-03-02'), 'A'), 'participation'] == pytest.approx(0.15)
    assert observed.at[(T('2026-03-03'), 'B'), 'participation'] == pytest.approx(0.1)
