"""Equalisation of a performance fee, checked against hand computations.

A fund launched on 1 November 2022 with 1,000 shares at 100, invested in one asset, with a fee of 20% above the
high-water mark crystallised on 30 December 2022. Each subscription buys the asset with the cash it brings, so the
NAV per share before the provision follows the asset.
"""
import numpy as np
import pandas as pd
import pytest

from fundshadow import PerformanceFee, ShareClass, run_fund
from fundshadow.equalisation import equalise, lots_from_flows
from fundshadow.portfolio import build_strategy

DATES = pd.bdate_range('2022-11-01', '2023-01-31')
YEAR_END = pd.Timestamp('2022-12-30')
FEE = PerformanceFee(0.2, method='hwm', first_crystallisation=YEAR_END, equalisation=True)


def path(points):
    """Asset price, linear between the given dates and flat after the last."""
    known = pd.Series(points, dtype=float)
    known.index = pd.to_datetime(known.index)
    return known.reindex(known.index.union(DATES)).interpolate('time').ffill().reindex(DATES)


def fund(prices, subscription, shares):
    """Lot A at the launch, a second lot subscribing ``shares`` at ``subscription``, investing what it pays."""
    flows = pd.DataFrame({'timestamp': [DATES[0], subscription], 'share_class': 'A',
                          'delta_shares': [1000.0, shares]})
    classes = [ShareClass('A', 'EUR', performance_fee=FEE)]
    fx = pd.DataFrame({'EUR': 1.0}, index=DATES)
    closes = prices.to_frame('X')

    def strategy(paid):
        trades = pd.DataFrame({'timestamp': [DATES[0], subscription], 'asset': 'X',
                               'quantity': [1000.0, paid / prices[subscription]],
                               'price': [100.0, prices[subscription]]})
        return build_strategy(trades, closes, fx, {}, 'EUR', DATES)

    # the amount paid by the second lot depends on its price: a first run gives it
    first = run_fund(strategy(0.0), flows, classes, fx, 'EUR')
    paid = shares * first.share_class('A').at[subscription, 'gross_nav']
    built = strategy(paid)
    history = run_fund(built, flows, classes, fx, 'EUR')
    return built, flows, classes, fx, history


def test_equalisation_credit():
    """Lot B subscribes 500 shares on 30 November at 120: it pays 120, the NAV 116 plus a credit of 4. At the year
    end, at 130, the class pays 20% x 30 = 6 per share; B owes only 20% x 10 = 2, so its credit of 4 is converted
    into shares at the NAV of 124: B is worth 128 per share subscribed, A 124."""
    prices = path({'2022-11-01': 100.0, '2022-11-30': 120.0, YEAR_END: 130.0})
    strategy, flows, classes, fx, history = fund(prices, pd.Timestamp('2022-11-30'), 500.0)
    states = history.share_class('A')
    assert states.at[pd.Timestamp('2022-11-30'), 'price'] == pytest.approx(120.0)
    assert states.at[YEAR_END, 'crystallised'] == pytest.approx(0.2 * 30 * 1500)
    result = equalise(history, 'A', lots_from_flows(flows, 'A'))
    at_year_end = result.lots.xs(YEAR_END, level='date')
    assert at_year_end['credit'].tolist() == pytest.approx([0.0, 4.0])
    assert at_year_end['value'].tolist() == pytest.approx([1000 * 124.0, 500 * 128.0])
    assert result.flows['delta_shares'].tolist() == pytest.approx([500 * 4 / 124])
    # the management company gets 20% of the gain of each lot: 6,000 on A and 1,000 on B
    assert states.at[YEAR_END, 'crystallised'] + result.fees.sum() == pytest.approx(7000.0)
    # with the conversions in the flows, the NAV per share is unchanged and the shares are those of the lots
    equalised = run_fund(strategy, pd.concat([flows, result.flows], ignore_index=True), classes, fx, 'EUR')
    after = equalised.share_class('A')
    assert np.allclose(after['nav'].dropna(), states['nav'].dropna())
    last = result.lots.xs(DATES[-1], level='date')['shares'].sum()
    assert after['shares'].iloc[-1] == pytest.approx(last)


def test_equalisation_debit():
    """Lot C subscribes 500 shares on 30 November at 80, below the high-water mark of 100: no credit. At the year
    end, at 90, the class pays no fee, but C has gained 10 per share: it owes 20% x 10 = 2, paid by redeeming shares
    at 90. C is worth 88 per share subscribed, A 90."""
    prices = path({'2022-11-01': 100.0, '2022-11-30': 80.0, YEAR_END: 90.0})
    strategy, flows, classes, fx, history = fund(prices, pd.Timestamp('2022-11-30'), 500.0)
    assert history.share_class('A').at[YEAR_END, 'crystallised'] == pytest.approx(0.0)
    result = equalise(history, 'A', lots_from_flows(flows, 'A'))
    at_year_end = result.lots.xs(YEAR_END, level='date')
    assert at_year_end['debit'].tolist() == pytest.approx([0.0, 2.0])
    assert at_year_end['value'].tolist() == pytest.approx([1000 * 90.0, 500 * 88.0])
    assert result.flows['delta_shares'].tolist() == pytest.approx([-500 * 2 / 90])
    assert result.fees.sum() == pytest.approx(1000.0)


def test_redemption_before_the_crystallisation():
    """Lot B, subscribed at 120 with a credit of 4, is redeemed on 15 December at 125 (NAV 120, provision 5): it
    receives the NAV and its credit, 4, which the management company does not get."""
    prices = path({'2022-11-01': 100.0, '2022-11-30': 120.0, '2022-12-15': 125.0, YEAR_END: 130.0})
    strategy, flows, classes, fx, history = fund(prices, pd.Timestamp('2022-11-30'), 500.0)
    lots = lots_from_flows(flows, 'A').assign(redemption=[pd.NaT, pd.Timestamp('2022-12-15')])
    result = equalise(history, 'A', lots)
    redeemed = result.lots.xs(pd.Timestamp('2022-12-15'), level='date')
    assert redeemed['credit'].iloc[1] == pytest.approx(4.0)
    assert result.fees.loc[pd.Timestamp('2022-12-15')] == pytest.approx(-500 * 4.0)


def test_equalisation_needs_the_method_hwm():
    with pytest.raises(ValueError, match='hwm'):
        PerformanceFee(0.2, method='indexed', equalisation=True)
