"""Interest rate swaps, checked against QuantLib and hand computations."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip('QuantLib')

from fundshadow import decompose, holdings  # noqa: E402
from fundshadow.bonds import FixedRateBond, FloatingRateBond  # noqa: E402
from fundshadow.portfolio import build_strategy  # noqa: E402
from fundshadow.swaps import InterestRateSwap, ZeroCurve, prepare_swaps  # noqa: E402

DATES = pd.bdate_range('2022-01-03', '2024-02-29')
START, MATURITY = pd.Timestamp('2022-01-05'), pd.Timestamp('2024-01-05')
FIXINGS = pd.Series(0.014, index=pd.bdate_range('2021-12-01', '2024-02-29'))
NOTIONAL = 10_000_000.0


def curve(rate=0.015):
    return ZeroCurve(pd.DataFrame({0.25: rate, 1.0: rate, 5.0: rate}, index=DATES))


def swap(receive='fixed', coupon=0.01, fixings=FIXINGS, rate='term', day_count='ACT/360'):
    fixed = FixedRateBond('FIX', START, MATURITY, coupon, frequency=1, day_count='30/360')
    floating = FloatingRateBond('FLT', START, MATURITY, spread=0.0, fixings=fixings, rate=rate, frequency=4,
                                day_count=day_count)
    return InterestRateSwap('IRS', fixed, floating, receive)


def quantlib_value(day, rate=0.015):
    """The same swap in QuantLib: VanillaSwap on Euribor 3 months, flat curve, coupons projected over their periods.
    The evaluation date and the fixings of Euribor are global in QuantLib: they are restored after."""
    import QuantLib as ql
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    today = ql.Date(day.day, day.month, day.year)
    index = None
    try:
        settings.evaluationDate = today
        ql.IborCoupon.createAtParCoupons()
        handle = ql.YieldTermStructureHandle(ql.FlatForward(today, rate, ql.Actual365Fixed(), ql.Continuous))
        index = ql.Euribor3M(handle)
        index.clearFixings()
        for date, value in FIXINGS[FIXINGS.index <= day].items():
            fixing = ql.Date(date.day, date.month, date.year)
            if index.isValidFixingDate(fixing):
                index.addFixing(fixing, value)
        start, end = ql.Date(5, 1, 2022), ql.Date(5, 1, 2024)

        def schedule(period):
            return ql.Schedule(start, end, period, ql.TARGET(), ql.Unadjusted, ql.Unadjusted,
                               ql.DateGeneration.Backward, False)

        instrument = ql.VanillaSwap(ql.VanillaSwap.Receiver, 100.0, schedule(ql.Period(ql.Annual)), 0.01,
                                    ql.Thirty360(ql.Thirty360.BondBasis), schedule(ql.Period(ql.Quarterly)), index,
                                    0.0, ql.Actual360(), ql.Following)
        instrument.setPricingEngine(ql.DiscountingSwapEngine(handle))
        return instrument.NPV()
    finally:
        if index is not None:
            index.clearFixings()
        settings.evaluationDate = previous


@pytest.mark.parametrize('day', ['2022-01-05', '2022-08-10', '2023-11-20'])
def test_value_matches_quantlib(day):
    day = pd.Timestamp(day)
    assert swap().value(day, curve()) == pytest.approx(quantlib_value(day), abs=1e-9)


def test_receiver_and_payer_are_opposite():
    day = pd.Timestamp('2022-08-10')
    assert swap('floating').value(day, curve()) == pytest.approx(-swap('fixed').value(day, curve()))


def test_dual_curve():
    """Projected on a higher curve, the floating coupons not fixed yet rise and the receiver of fixed loses."""
    day = pd.Timestamp('2022-08-10')
    single = swap().value(day, curve())
    dual = swap().value(day, curve(), projection=curve(0.02))
    assert dual < single - 0.5


def run(executions, discount=None, values=None, the_swap=None):
    the_swap = the_swap or swap()
    executions, prices, corporate = prepare_swaps([the_swap], executions, DATES, discount or curve(), values=values)
    return build_strategy(executions, prices, pd.DataFrame({'EUR': 1.0}, index=DATES), {}, 'EUR', DATES, corporate)


def test_swap_held_to_maturity_earns_its_net_coupons():
    """Entered at no cost: whatever the curve, the PnL is the sum of the net coupons, received or paid."""
    built = run(pd.DataFrame({'timestamp': [START], 'asset': 'IRS', 'quantity': NOTIONAL}))
    flows = swap().cashflows()
    coupons = flows.sum() - 100.0
    assert (flows.iloc[:-1] < 0).any() and (flows.iloc[:-1] > 0).any()  # coupons received and paid
    total = decompose(built.trades, built.closes, built.ratios).total
    assert total['pnl_total'] == pytest.approx(NOTIONAL * coupons / 100.0)
    assert holdings(built.trades, built.closes, built.ratios)['IRS'].iloc[-1] == pytest.approx(0.0, abs=1e-6)


def test_unwind_at_the_value_received():
    """Entered at an upfront of 0.10 paid, unwound on 10 August 2022 receiving 0.35 per 100."""
    day = pd.Timestamp('2022-08-10')
    trades = pd.DataFrame({'timestamp': [START, day], 'asset': 'IRS', 'quantity': [NOTIONAL, -NOTIONAL],
                           'price': [0.10, 0.35]})
    built = run(trades)
    received = swap().cashflows()
    received = received[(received.index > START) & (received.index <= day)].sum()
    total = decompose(built.trades, built.closes, built.ratios).total['pnl_total']
    assert total == pytest.approx(NOTIONAL * (received - 0.10 + 0.35) / 100.0)


def test_supplied_values_take_priority():
    values = pd.DataFrame({'IRS': 0.5}, index=DATES)
    built = run(pd.DataFrame({'timestamp': [START], 'asset': 'IRS', 'quantity': NOTIONAL}), values=values)
    assert built.closes.at[pd.Timestamp('2022-08-10'), 'IRS'] == pytest.approx(1.005)


def test_overnight_index_swap():
    """An ESTR swap receiving the compounded rate against no fixed coupon, on a flat curve, with overnight fixings
    equal to the curve: the floating leg is worth 100 (G - DF(T)), G being the compounding observed in the current
    period (1 at its start), as the coupons telescope."""
    rate = 0.015
    days = pd.bdate_range('2021-12-01', '2024-02-29')
    nights = (days[1:] - days[:-1]).days.to_numpy().astype(float)
    nights = np.append(nights, 3.0)
    fixings = pd.Series((np.exp(rate * nights / 365) - 1) * 360 / nights, index=days)
    ois = swap('floating', coupon=0.0, fixings=fixings, rate='compounded')
    for day, observed in ((START, 0), (pd.Timestamp('2022-08-10'), (pd.Timestamp('2022-08-10')
                                                                    - pd.Timestamp('2022-07-05')).days)):
        discount = np.exp(-rate * (MATURITY - day).days / 365)
        assert ois.value(day, curve(rate)) == pytest.approx(100 * (np.exp(rate * observed / 365) - discount),
                                                            abs=2e-3)
