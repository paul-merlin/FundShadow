"""Ex-coupon periods, amortizing bonds, called bonds and inflation-linked bonds, checked against hand computations."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip('QuantLib')

from fundshadow import decompose, holdings  # noqa: E402
from fundshadow.bonds import FixedRateBond, InflationLinkedBond, prepare_bonds  # noqa: E402
from fundshadow.portfolio import build_strategy  # noqa: E402

NOMINAL = 1_000_000.0


def hold(bond, dates, bought, clean=100.0, price=100.0, accrual='settlement'):
    """The bond bought on ``bought`` at ``price`` and held, the clean close constant."""
    execution = pd.DataFrame({'timestamp': [pd.Timestamp(bought)], 'asset': bond.asset, 'quantity': NOMINAL,
                              'price': price})
    prices = pd.DataFrame({bond.asset: clean}, index=dates)
    fx = pd.DataFrame({'EUR': 1.0}, index=dates)
    executions, prices, corporate = prepare_bonds([bond], execution, prices, dates, accrual=accrual)
    built = build_strategy(executions, prices, fx, {}, 'EUR', dates, corporate)
    return built, decompose(built.trades, built.closes, built.ratios).total


# a gilt: 4% paid on 7 March and 7 September, settled the next business day, ex-coupon 7 business days before
GILT = FixedRateBond('GILT', '2020-03-07', '2025-03-07', 0.04, frequency=2, calendar='UnitedKingdom',
                     settlement_days=1, ex_coupon_days=7)


def test_ex_coupon_period_of_a_gilt():
    """The coupon of Wednesday 7 September 2022 goes ex on Friday 26 August (Monday 29 August is a bank holiday):
    a trade settled on Tuesday 30 August pays a negative accrued interest of 8 days of the 184 of the period, and
    the coupon is detached at the close of Thursday 25 August, whose trades settle on the ex-date."""
    payment = pd.Timestamp('2022-09-07')
    assert GILT.ex_date(payment) == pd.Timestamp('2022-08-26')
    assert GILT.accrued([pd.Timestamp('2022-08-30')])[0] == pytest.approx(-2.0 * 8 / 184)
    dates = pd.bdate_range('2022-08-01', '2022-09-30')
    built, total = hold(GILT, dates, '2022-08-01')
    corporate = built.trades[built.trades['corporate']]
    assert corporate['timestamp'].tolist() == [pd.Timestamp('2022-08-25')]
    # bought at the clean close and held at a constant clean price: the PnL is the accrued interest earned
    accrued = GILT.accrued([pd.Timestamp('2022-10-03'), pd.Timestamp('2022-08-02')])
    assert total['pnl_total'] == pytest.approx(NOMINAL * (2.0 + accrued[0] - accrued[1]) / 100)


# 5% annual coupon, a quarter of the nominal repaid in June 2022 and in June 2023, the rest at the maturity
AMORTIZING = FixedRateBond('AMORT', '2020-06-15', '2024-06-15', 0.05, day_count='30/360',
                           amortisation={'2022-06-15': 25.0, '2023-06-15': 25.0})


def test_amortizing_bond():
    """Coupons on the nominal outstanding: 5 in 2022, 3.75 in 2023 and 2.5 in 2024 (paid on Monday 17 June), with
    the principal. Held from a coupon date at a constant clean price of 100, the PnL is the coupons."""
    flows = AMORTIZING.cashflows()
    assert flows.loc['2022-06-15'] == pytest.approx(5.0 + 25.0)
    assert flows.loc['2023-06-15'] == pytest.approx(3.75 + 25.0)
    assert flows.loc['2024-06-17'] == pytest.approx(2.5 + 50.0)
    assert AMORTIZING.scale(pd.DatetimeIndex(['2022-06-14', '2022-06-15', '2023-06-15'])).tolist() == [1.0, 0.75,
                                                                                                        0.5]
    dates = pd.bdate_range('2021-06-01', '2024-07-31')
    built, total = hold(AMORTIZING, dates, '2021-06-11')  # settled on the coupon date of 15 June 2021
    assert total['pnl_total'] == pytest.approx(NOMINAL * (5.0 + 3.75 + 2.5) / 100)
    held = holdings(built.trades, built.closes, built.ratios)['AMORT']
    assert held.loc['2023-12-01'] == pytest.approx(NOMINAL)  # an original nominal, priced on the half outstanding
    assert built.closes.at[pd.Timestamp('2023-12-01'), 'AMORT'] == pytest.approx(
        0.5 * (100 + 5.0 * 170 / 360) / 100)  # settled on 5 December 2023: 170 days of 30/360
    assert held.iloc[-1] == pytest.approx(0.0, abs=1e-6)
    with pytest.raises(ValueError, match='original nominal'):
        hold(AMORTIZING, dates, '2021-06-11', accrual='valuation')


def test_called_bond():
    """Callable at 101, called on 15 September 2023, half a year after its coupon of 15 March: held from 2021 at a
    constant clean price of 100, the PnL is the coupons of 2022 and 2023, the premium of 1 and the 2 accrued."""
    bond = FixedRateBond('CALLED', '2020-03-15', '2026-03-15', 0.04, day_count='30/360', call=('2023-09-15', 101.0))
    assert bond.cashflows().index[-1] == pd.Timestamp('2023-09-15')
    assert bond.cashflows().iloc[-1] == pytest.approx(101.0 + 2.0)
    dates = pd.bdate_range('2021-03-01', '2023-12-29')
    built, total = hold(bond, dates, '2021-03-11')
    assert total['pnl_total'] == pytest.approx(NOMINAL * (4.0 + 4.0 + 1.0 + 2.0) / 100)
    assert holdings(built.trades, built.closes, built.ratios)['CALLED'].iloc[-1] == pytest.approx(0.0, abs=1e-6)


def cpi(monthly_growth):
    months = pd.period_range('2019-10', '2024-12', freq='M')
    return pd.Series(100.0 * (1 + monthly_growth) ** np.arange(len(months)), index=months.to_timestamp())


def by_hand(index, date):
    """Reference index of a day: the index of 3 and 2 months before, interpolated by the day of the month."""
    date = pd.Timestamp(date)
    month = date.to_period('M')
    first, second = index[(month - 3).to_timestamp()], index[(month - 2).to_timestamp()]
    return first + (date.day - 1) / date.days_in_month * (second - first)


def test_inflation_linked_bond():
    """An OAT€i paying 0.1% real on 25 July, from 2020 to 2023, the index growing by 0.25% a month. The coupon and the
    redemption are indexed; the bond, bought at a real clean price of 100 and held, earns the indexed flows."""
    index = cpi(0.0025)
    bond = InflationLinkedBond('OATEI', '2020-07-25', '2023-07-25', 0.001, index)
    base = by_hand(index, '2020-07-25')
    assert bond.base == pytest.approx(base)
    flows = bond.cashflows()
    assert flows.loc['2021-07-26'] == pytest.approx(0.1 * by_hand(index, '2021-07-26') / base)  # paid on Monday
    assert flows.iloc[-1] == pytest.approx(0.1 * by_hand(index, '2023-07-25') / base
                                           + 100.0 * by_hand(index, '2023-07-25') / base)
    dates = pd.bdate_range('2021-01-04', '2023-08-31')
    built, total = hold(bond, dates, '2021-01-04')
    settlement = bond.settlement_date('2021-01-04')
    paid = bond.index_ratio([settlement])[0] * (100.0 + bond.accrued([settlement])[0])
    assert total['pnl_total'] == pytest.approx(NOMINAL * (flows[flows.index > settlement].sum() - paid) / 100)
    assert holdings(built.trades, built.closes, built.ratios)['OATEI'].iloc[-1] == pytest.approx(0.0, abs=1e-6)


def test_redemption_is_floored_at_par():
    bond = InflationLinkedBond('OATEI', '2020-07-25', '2023-07-25', 0.001, cpi(-0.001))
    assert bond.cashflows().iloc[-1] == pytest.approx(100.0 + 0.1 * bond.index_ratio(['2023-07-25'])[0])
    unfloored = InflationLinkedBond('OATEI', '2020-07-25', '2023-07-25', 0.001, cpi(-0.001), floor=False)
    assert unfloored.cashflows().iloc[-1] < 100.0
