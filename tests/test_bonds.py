"""Fixed-rate bonds, checked against hand computations."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip('QuantLib')

from fundshadow import decompose, holdings  # noqa: E402
from fundshadow.bonds import FixedRateBond, FloatingRateBond, prepare_bonds  # noqa: E402
from fundshadow.portfolio import build_strategy  # noqa: E402

# 4% annual coupon, 30/360, coupons on 15 March 2022, 2023 and 2024 (business days), redeemed on 15 March 2024
BOND = FixedRateBond('BOND', '2020-03-15', '2024-03-15', 0.04, frequency=1, day_count='30/360')
DATES = pd.bdate_range('2021-03-01', '2024-04-30')
NOMINAL = 1_000_000.0


def test_accrued_interest_by_hand():
    # traded on Thursday 10 June 2021, settled on Monday 14 June: 89 days of 30/360 since 15 March
    assert BOND.settlement_date('2021-06-10') == pd.Timestamp('2021-06-14')
    assert BOND.accrued([pd.Timestamp('2021-06-14')])[0] == pytest.approx(4 * 89 / 360)


def test_clean_price_from_yield_by_hand():
    # traded on Thursday 11 March 2021, settled on the coupon date of Monday 15 March: three coupons left
    assert BOND.clean_price(0.05, '2021-03-11') == pytest.approx(4 / 1.05 + 4 / 1.05 ** 2 + 104 / 1.05 ** 3)


def strategy(executions, accrual, clean=100.0):
    prices = pd.DataFrame({'BOND': clean}, index=DATES[DATES <= '2024-03-15'])
    fx = pd.DataFrame({'EUR': 1.0}, index=DATES)
    executions, prices, corporate = prepare_bonds([BOND], executions, prices, DATES, accrual=accrual)
    return build_strategy(executions, prices, fx, {}, 'EUR', DATES, corporate)


@pytest.mark.parametrize('accrual', ['settlement', 'valuation'])
def test_buy_and_hold_earns_the_coupons(accrual):
    """Bought at par on 11 March 2021 (settled on a coupon date, no accrued interest) and held to maturity: the PnL is
    the three coupons, whatever the accrual convention of the valuation."""
    execution = pd.DataFrame({'timestamp': [pd.Timestamp('2021-03-11')], 'asset': 'BOND', 'quantity': NOMINAL,
                              'price': 100.0})
    built = strategy(execution, accrual)
    total = decompose(built.trades, built.closes, built.ratios).total
    assert total['pnl_total'] == pytest.approx(3 * 0.04 * NOMINAL)
    if accrual == 'settlement':
        assert total['pnl_execution'] == pytest.approx(0.0, abs=1e-6)  # bought at the clean close
    corporate = built.trades[built.trades['corporate']]
    assert len(corporate) == 3  # two coupons and the redemption with the last coupon
    assert (corporate['quantity'] * corporate['price']).sum() == pytest.approx(-(3 * 0.04 + 1.0) * NOMINAL)
    assert holdings(built.trades, built.closes, built.ratios)['BOND'].iloc[-1] == pytest.approx(0.0, abs=1e-6)


def test_order_in_yield_is_the_order_at_its_clean_price():
    yield_order = pd.DataFrame({'timestamp': [pd.Timestamp('2021-06-10')], 'asset': 'BOND', 'quantity': NOMINAL,
                                'yield': 0.05, 'price': np.nan})
    price_order = yield_order.drop(columns='yield').assign(price=BOND.clean_price(0.05, '2021-06-10'))
    by_yield, by_price = strategy(yield_order, 'settlement'), strategy(price_order, 'settlement')
    np.testing.assert_allclose(by_yield.trades['price'], by_price.trades['price'])
    # paid: clean price plus 89 days of accrued interest, per unit of nominal
    paid = by_yield.trades.loc[~by_yield.trades['corporate'], 'price'].iloc[0]
    assert paid == pytest.approx((BOND.clean_price(0.05, '2021-06-10') + 4 * 89 / 360) / 100)


def test_coupon_drops_the_dirty_price_on_its_ex_date():
    """With the accrual at settlement, the coupon of 15 March 2022 belongs to the trades settled before it: the ex-date
    is Friday 11 March 2022, two business days before."""
    _, prices, corporate = prepare_bonds([BOND], pd.DataFrame(columns=['timestamp', 'asset', 'quantity', 'price']),
                                         pd.DataFrame({'BOND': 100.0}, index=DATES), DATES)
    first = corporate.iloc[1]  # the coupon of 15 March 2021 is detached on 11 March 2021
    assert corporate.iloc[0]['date'] == pd.Timestamp('2021-03-11')
    assert first['date'] == pd.Timestamp('2022-03-11')
    before, after = prices.at[pd.Timestamp('2022-03-10'), 'BOND'], prices.at[pd.Timestamp('2022-03-11'), 'BOND']
    # the day before, settled on Monday 14 March: 359 days accrued; on the ex-date, settled on 15 March: none
    assert before - after == pytest.approx(0.04 * 359 / 360, abs=1e-12)
    assert (first['shares'], first['dividend']) == (1.0, pytest.approx(0.04))


def test_accrual_at_the_valuation_date():
    """Accounting of a fund: accrued interest to the valuation date, the coupon leaving it at the ex-date."""
    _, prices, _ = prepare_bonds([BOND], pd.DataFrame(columns=['timestamp', 'asset', 'quantity', 'price']),
                                 pd.DataFrame({'BOND': 100.0}, index=DATES), DATES, accrual='valuation')
    # Thursday 10 June 2021: 85 days of 30/360 since 15 March
    assert prices.at[pd.Timestamp('2021-06-10'), 'BOND'] == pytest.approx(1 + 0.04 * 85 / 360)
    # Friday 11 March 2022, ex-date: 356 days accrued, less the coupon paid on 15 March to the previous holders
    assert prices.at[pd.Timestamp('2022-03-11'), 'BOND'] == pytest.approx(1 + 0.04 * 356 / 360 - 0.04)


def fixings(value=0.02, start='2021-06-01', end='2023-12-29'):
    return pd.Series(value, index=pd.bdate_range(start, end))


def test_term_rate_coupon_by_hand():
    """Euribor 3 months + 50 bp: the period from Monday 17 January to Sunday 17 April 2022 (90 days) takes the fixing
    of Thursday 13 January, two business days before; it is paid on Tuesday 19 April, after Easter Monday."""
    rates = fixings(0.01)
    rates[pd.Timestamp('2022-01-13')] = 0.02
    bond = FloatingRateBond('FRN', '2022-01-17', '2023-01-17', spread=0.005, fixings=rates)
    flows = bond.cashflows()
    assert flows.index[0] == pd.Timestamp('2022-04-19')
    assert flows.iloc[0] == pytest.approx(100 * 0.025 * 90 / 360)
    # accrued interest of a trade settled on 2 March 2022: 44 days
    assert bond.accrued([pd.Timestamp('2022-03-02')])[0] == pytest.approx(100 * 0.025 * 44 / 360)
    floored = FloatingRateBond('FRN', '2022-01-17', '2023-01-17', spread=0.005, fixings=fixings(-0.005),
                               index_floor=0.0)
    assert floored.cashflows().iloc[0] == pytest.approx(100 * 0.005 * 90 / 360)


def test_compounded_overnight_coupon_by_hand():
    """ESTR compounded + 30 bp from Friday 15 July to Saturday 15 October 2022 (92 days, no TARGET holiday): each
    business day earns the rate over the calendar days until the next one."""
    bond = FloatingRateBond('FRN', '2022-07-15', '2023-07-15', spread=0.003, fixings=fixings(0.02), rate='compounded')
    days = pd.bdate_range('2022-07-15', '2022-10-14')
    nights = np.diff(days.append(pd.DatetimeIndex(['2022-10-15']))).astype('timedelta64[D]').astype(float)
    growth = np.prod(1 + 0.02 * nights / 360)
    assert bond.cashflows().iloc[0] == pytest.approx(100 * (growth - 1 + 0.003 * 92 / 360))
    # a fixing after the last observation of the period (lookback of 5 business days) does not change the coupon
    rates = fixings(0.02)
    rates[rates.index >= pd.Timestamp('2022-10-10')] = 0.05
    shifted = FloatingRateBond('FRN', '2022-07-15', '2023-07-15', spread=0.003, fixings=rates, rate='compounded')
    assert shifted.cashflows().iloc[0] == pytest.approx(bond.cashflows().iloc[0])


def test_floating_rate_bond_held_to_maturity_earns_its_coupons():
    bond = FloatingRateBond('FRN', '2022-07-15', '2023-07-15', spread=0.005, fixings=fixings(0.02))
    dates = pd.bdate_range('2022-07-01', '2023-08-31')
    execution = pd.DataFrame({'timestamp': [pd.Timestamp('2022-07-13')], 'asset': 'FRN', 'quantity': NOMINAL,
                              'price': 100.0})
    executions, prices, corporate = prepare_bonds([bond], execution, pd.DataFrame({'FRN': 100.0}, index=dates), dates)
    built = build_strategy(executions, prices, pd.DataFrame({'EUR': 1.0}, index=dates), {}, 'EUR', dates, corporate)
    total = decompose(built.trades, built.closes, built.ratios).total
    assert total['pnl_total'] == pytest.approx(NOMINAL * 0.025 * 365 / 360)
    assert total['pnl_execution'] == pytest.approx(0.0, abs=1e-6)


def test_missing_fixing_is_an_error():
    bond = FloatingRateBond('FRN', '2022-07-15', '2023-07-15', spread=0.005, fixings=fixings(end='2022-12-30'))
    assert np.isnan(bond.cashflows().iloc[-1])
    with pytest.raises(ValueError, match='No fixing'):
        bond.accrued([pd.Timestamp('2023-03-01')])
