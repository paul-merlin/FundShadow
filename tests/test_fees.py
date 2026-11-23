"""Performance fees (AFG-AFTI guide, July 2022)."""
import numpy as np
import pandas as pd
import pytest

from fundattrib import decompose
from fundattrib.fees import PerformanceFee, PerformanceProvision
from fundattrib.fund import ShareClass, run_fund
from fundattrib.share import share_fees, share_fraction, transpose
from test_fund import DATES, fund, market

YEARS = pd.DatetimeIndex(['2019-12-31'] + ['{}-12-31'.format(y) for y in range(2020, 2026)])


def yearly(fee, fund_returns, index_returns, shares=1.0, start=100.0):
    """Provision of a class valued once a year, without flows: returns the amounts crystallised each year."""
    fee.benchmark = pd.Series(np.cumprod([1.0] + [1 + r for r in index_returns]), YEARS[:len(index_returns) + 1])
    state = PerformanceProvision(fee, YEARS[:len(fund_returns) + 1])
    state.settle(0, 0.0, 0.0, 0.0, shares, 0.0, start / shares)
    net, acquired = start, []
    for k, r in enumerate(fund_returns, start=1):
        gross = (net + state.provision) * (1 + r)
        provision = state.accrue(k, gross, shares)
        acquired.append(state.settle(k, gross, provision, shares, 0.0, 0.0, np.nan))
        net = gross - provision
    return np.array(acquired)


def test_underperformance_is_forgotten_after_five_years():
    """Illustration 2 of the guide: the underperformance of year 1, partly compensated, is forgotten in year 6."""
    fund_returns = [0.0, 0.05, 0.03, 0.06, 0.01, 0.05]
    index_returns = [0.10, 0.02, 0.06, 0.0, 0.01, 0.01]
    acquired = yearly(PerformanceFee(0.2), fund_returns, index_returns)
    assert (acquired[:5] == 0).all()
    # year 6: outperformance of 4% of the assets, minus the 3% (in amount) of year 3 not compensated yet
    assets = 100 * np.cumprod(1 + np.array(fund_returns))
    expected = 0.2 * (assets[4] * 0.04 - assets[1] * 0.03)
    assert acquired[5] == pytest.approx(expected)
    # with a longer reference period, the rest of year 1 (10, minus the outperformances of years 2 and 4) is still to
    # be caught up
    acquired = yearly(PerformanceFee(0.2, reference_years=10), fund_returns, index_returns)
    rest = 100 * 0.10 - assets[0] * 0.03 - assets[2] * 0.06
    assert acquired[5] == pytest.approx(expected - 0.2 * rest)


def test_outperformance_is_charged_every_year():
    acquired = yearly(PerformanceFee(0.2), [0.10, -0.04], [0.05, -0.05])
    assert acquired == pytest.approx([0.2 * 5.0, 0.2 * (110 - 1) * 0.01])
    # positivity condition: no fee in year 2, the return of the share is negative
    acquired = yearly(PerformanceFee(0.2, positive_return=True), [0.10, -0.04], [0.05, -0.05])
    assert acquired == pytest.approx([1.0, 0.0])


def test_high_water_mark():
    # the NAV falls below the high-water mark in year 2 and only exceeds it again in year 4
    acquired = yearly(PerformanceFee(0.2, method='hwm'), [0.10, -0.10, 0.05, 0.10], [0.0] * 4)
    assert acquired[0] == pytest.approx(2.0)
    assert acquired[1] == acquired[2] == 0
    hwm, net = 108.0, 108.0 * 0.9 * 1.05 * 1.10
    assert acquired[3] == pytest.approx(0.2 * (net - hwm))


@pytest.mark.parametrize('method, volume_effect', [('indexed', False), ('reference_nav', True), ('hwm', True)])
def test_subscription_and_provision(method, volume_effect):
    """Example of the guide: three shares bought at 1000 are worth 1500 before the provision of 20% (NAV 1400); a
    fourth one is bought at 1400. Only the per share methods raise the provision (volume effect)."""
    dates = pd.DatetimeIndex(['2021-01-04', '2021-06-30', '2021-07-01'])
    state = PerformanceProvision(PerformanceFee(0.2, method=method), dates)
    state.settle(0, 0.0, 0.0, 0.0, 3.0, 0.0, 1000.0)
    provision = state.accrue(1, 4500.0, 3.0)
    assert provision == pytest.approx(300.0)
    state.settle(1, 4500.0, provision, 3.0, 1.0, 0.0, 1400.0)
    after = state.accrue(2, 4500.0 + 1400.0, 4.0)
    assert after == pytest.approx(380.0 if volume_effect else 300.0)


@pytest.mark.parametrize('flows', ['gross', 'net'])
def test_redemption_acquires_its_share_of_the_provision(flows):
    """One share out of four is redeemed and, the same day, half a share is subscribed: counted gross, the whole
    redeemed share acquires its provision; counted net, only half a share does."""
    dates = pd.DatetimeIndex(['2021-01-04', '2021-06-30', '2021-07-01'])
    state = PerformanceProvision(PerformanceFee(0.2, flows=flows), dates)
    state.settle(0, 0.0, 0.0, 0.0, 4.0, 0.0, 1000.0)
    provision = state.accrue(1, 6000.0, 4.0)
    redeemed = 1.0 if flows == 'gross' else 0.5
    assert state.settle(1, 6000.0, provision, 4.0, 0.5, 1.0, 1400.0) == pytest.approx(provision * redeemed / 4)
    assert state.provision == pytest.approx(provision * (1 - redeemed / 4))
    # the fictitious fund loses the value per share of the redeemed shares and gains the subscriptions at the NAV
    assert state.indexed == pytest.approx(4000.0 * (1 - redeemed / 4) + (0.5 if flows == 'gross' else 0.0) * 1400.0)


@pytest.mark.parametrize('method, flows', [('indexed', 'gross'), ('indexed', 'net'), ('reference_nav', 'gross'),
                                           ('hwm', 'gross')])
@pytest.mark.parametrize('seed', range(2))
def test_share_return_is_exactly_attributed_with_performance_fees(method, flows, seed):
    """Proposition 3 still holds: the performance fee is a charge of the share when it is provisioned."""
    strategy, _, fx = fund(seed)
    rng = np.random.default_rng(seed + 2)
    flow_dates = DATES[np.sort(rng.choice(np.arange(1, len(DATES)), 12, replace=False))]
    orders = pd.DataFrame({'timestamp': np.concatenate([[DATES[0]], flow_dates]), 'share_class': 'I',
                           'delta_shares': np.concatenate([[3000.0], rng.normal(0, 300, 12).round()])})
    # subscriptions and redemptions on the same dates
    crossing = pd.DataFrame({'timestamp': flow_dates[::2], 'share_class': 'I', 'delta_shares': 150.0})
    orders = pd.concat([orders, crossing.assign(delta_shares=-crossing['delta_shares']), crossing], ignore_index=True)
    index = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.005, len(DATES)))), DATES)
    performance = PerformanceFee(0.2, method=method, benchmark=index, hurdle=0.02, financial_year='M',
                                 first_crystallisation=DATES[15], flows=flows)
    history = run_fund(strategy, orders, [ShareClass('I', 'EUR', fee=0.01, performance_fee=performance)], fx, 'EUR')
    states = history.share_class('I')
    assert states['performance_fee'].abs().sum() > 0
    np.testing.assert_allclose(states['fee'], states['management_fee'] + states['performance_fee'] + states['charges'])
    # the provisions of the period are either still provisioned, or acquired at a crystallisation or a redemption
    assert states['performance_fee'].sum() == pytest.approx(states['crystallised'].sum()
                                                           + states['provision'].iloc[-1])
    nav = states['value'] / states['shares'] / states['fx']
    whole = transpose(strategy, share_fraction(history, 'I'))
    pnl = decompose(whole.trades, whole.closes, whole.ratios).total['pnl_total']
    assert pnl - share_fees(history, 'I').sum() == pytest.approx(nav.iloc[-1] - nav.iloc[0], rel=1e-9)
