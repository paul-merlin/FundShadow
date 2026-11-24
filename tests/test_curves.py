"""Curves bootstrapped from market quotes: the swaps quoted are worth nothing at their quoted rate."""
import pandas as pd
import pytest

pytest.importorskip('QuantLib')

from fundshadow.bonds import FixedRateBond, FloatingRateBond  # noqa: E402
from fundshadow.credit import CreditDefaultSwap  # noqa: E402
from fundshadow.curves import ZeroCurve, bootstrap  # noqa: E402
from fundshadow.swaps import InterestRateSwap  # noqa: E402

DAYS = pd.DatetimeIndex(['2022-01-03', '2022-01-04'])
OIS = pd.DataFrame({'1W': 0.010, '1M': 0.011, '3M': 0.012, '6M': 0.013, '1Y': 0.015, '2Y': 0.018, '5Y': 0.022,
                    '10Y': 0.025}, index=DAYS)
EURIBOR = pd.DataFrame({'3M': 0.013, '1Y': 0.016, '2Y': 0.019, '5Y': 0.023, '10Y': 0.026}, index=DAYS)
DAY, SPOT = pd.Timestamp('2022-01-03'), pd.Timestamp('2022-01-05')
TOLERANCE = 1e-8
ADJUSTED = 'modified_following'


@pytest.fixture(scope='module')
def curves():
    ois = bootstrap(OIS)
    return ois, bootstrap(EURIBOR, 'EURIBOR3M', discount=ois)


def at_par(years, rate, floating):
    end = SPOT + pd.DateOffset(years=years)
    if floating == 'ESTR':
        fixed = FixedRateBond('F', SPOT, end, rate, frequency=1, day_count='ACT/360', adjustment=ADJUSTED)
        leg = FloatingRateBond('L', SPOT, end, 0.0, pd.Series(0.01, index=[DAY]), rate='compounded', frequency=1,
                               adjustment=ADJUSTED)
    else:
        fixed = FixedRateBond('F', SPOT, end, rate, frequency=1, day_count='30/360', adjustment=ADJUSTED)
        # the Euribor of the day fixes the first period: the 3-month deposit quoted
        leg = FloatingRateBond('L', SPOT, end, 0.0, pd.Series(0.013, index=[DAY]), frequency=4,
                               adjustment=ADJUSTED)
    return InterestRateSwap('S', fixed, leg)


@pytest.mark.parametrize('years', [1, 2, 5, 10])
def test_overnight_swaps_are_repriced(curves, years):
    ois, _ = curves
    rate = OIS.at[DAY, '{}Y'.format(years)]
    assert at_par(years, rate, 'ESTR').value(DAY, ois) == pytest.approx(0.0, abs=TOLERANCE)


@pytest.mark.parametrize('years', [1, 2, 5, 10])
def test_euribor_swaps_are_repriced_on_two_curves(curves, years):
    ois, euribor = curves
    rate = EURIBOR.at[DAY, '{}Y'.format(years)]
    assert at_par(years, rate, 'EURIBOR').value(DAY, ois, euribor) == pytest.approx(0.0, abs=TOLERANCE)
    # projected on the overnight curve instead, the floating coupons are lower: the receiver of fixed gains
    assert at_par(years, rate, 'EURIBOR').value(DAY, ois) > 1e-3


def test_curves_do_not_move_with_quantlib_settings(curves):
    import QuantLib as ql
    ois, _ = curves
    target = [pd.Timestamp('2027-01-05')]
    before = ois.discount(DAY, target)[0]
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    try:
        settings.evaluationDate = ql.Date(1, 6, 2023)
        assert ois.discount(DAY, target)[0] == pytest.approx(before, abs=1e-15)
    finally:
        settings.evaluationDate = previous


def test_sampled_zero_curve(curves):
    ois, _ = curves
    zeros = ois.zero_curve()
    assert isinstance(zeros, ZeroCurve)
    target = pd.DatetimeIndex(['2023-01-03', '2027-01-04', '2032-01-05'])
    assert zeros.discount(DAY, target) == pytest.approx(ois.discount(DAY, target), rel=1e-4)


def test_a_cds_on_a_bootstrapped_curve(curves):
    """The curve of a date serves the following days: QuantLib sees it from the valuation date."""
    ois, _ = curves
    contract = CreditDefaultSwap('CDS', '2026-12-20', start='2021-12-20')
    later = pd.Timestamp('2022-01-10')
    # at the spread of its coupon, a CDS is worth its accrued premium
    assert contract.value(later, ois, 0.01) == pytest.approx(contract.accrued(later), abs=1e-4)
    assert contract.value(later, ois, 0.02) < -4.0
