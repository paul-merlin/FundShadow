"""Stress scenarios by hand. A euro fund of 18,000 on Friday 6 March 2026: 1,000 A at 10 (a stop-loss on 400 at 9
in the order book), 100 U at 50 dollars (the dollar at 0.9; a stop-loss on 50 at 45 kept by the broker), an index
future sold at 2,000, 20 shares of a daily target fund F at 100, 1,500 of cash."""
import numpy as np
import pandas as pd
import pytest

from fundshadow.leverage import BASE_CASH
from fundshadow.financing import FinancingContract
from fundshadow.stress import CollateralAgreement, FundState, FundTools, Scenario, historical_shocks, run_stress
from fundshadow.target_funds import FundTerms

T = pd.Timestamp
DATE = T('2026-03-06')


def state():
    orders = pd.DataFrame({'order_id': [1, 2], 'asset': ['A', 'U'], 'quantity': [-400.0, -50.0],
                           'type': 'stop', 'stop_price': [9.0, 45.0], 'limit_price': np.nan,
                           'held_by': ['exchange', 'broker'], 'remaining': [-400.0, -50.0]})
    exposures = pd.DataFrame({'kind': ['security', 'security', 'future', 'security', 'cash'],
                              'exposure': [10000.0, 4500.0, -2000.0, 2000.0, 1500.0],
                              'underlying': ['A', 'U', 'FUT', 'F', BASE_CASH], 'hedge': None, 'exempt': False},
                             index=['A', 'U', 'FUT', 'F', BASE_CASH])
    return FundState(
        date=DATE, nav=18000.0, cash=1500.0,
        positions=pd.Series({'A': 1000.0, 'U': 100.0, 'FUT': -1.0, 'F': 20.0}),
        prices=pd.Series({'A': 10.0, 'U': 50.0, 'FUT': 2000.0, 'F': 100.0}),
        fx=pd.Series({'EUR': 1.0, 'USD': 0.9}), currencies={'U': 'USD'}, kinds={'FUT': 'future'},
        asset_classes={'A': 'equity', 'U': 'equity', 'FUT': 'equity'},
        adv=pd.Series({'A': 1000.0, 'U': 100000.0}), orders=orders, target_terms={'F': FundTerms()},
        exposures=exposures)


def crash():
    """Equities -20%, the dollar -10%, F -5%, volumes halved, prices gapping; 50% of the NAV redeemed."""
    return Scenario('crash', shocks={'F': -0.05}, classes={'equity': -0.2}, fx={'USD': -0.1}, volume=0.5,
                    redemption=0.5)


def test_pnl_and_orders():
    result = run_stress(state(), crash())
    pnl = result.pnl['pnl_orders']
    # A falls to 8: the stop sells 400 at 8 in the gap; U 100 x (40 x 0.81 - 50 x 0.9); the future sold gains 400
    assert pnl.to_dict() == pytest.approx({'A': -2000.0, 'U': -1260.0, 'FUT': 400.0, 'F': -100.0})
    assert result.summary['nav_after'] == pytest.approx(15040.0)
    assert result.pnl.at['A', 'executed'] == -400.0
    # the stop of U, kept by the broker, is triggered but not counted: 50 x 50 x 0.9
    assert result.summary['untrusted_orders'] == pytest.approx(2250.0)


def test_cash_and_coverage():
    result = run_stress(state(), crash())
    cash = result.cash
    # Friday: the cash and the 3,200 of the stop; Monday: the margin of the future, a day of A (100 shares at 8,
    # half the volume) and all of U; Wednesday 11: F, dealt on Friday, paid at T+3
    assert cash.loc[DATE].sum() == pytest.approx(4700.0)
    assert cash.at[T('2026-03-09'), 'margin'] == pytest.approx(400.0)
    assert cash.at[T('2026-03-09'), 'listed'] == pytest.approx(800.0 + 3240.0)
    assert cash.at[T('2026-03-11'), 'target funds'] == pytest.approx(1900.0)
    summary = result.summary
    assert summary['redemption'] == pytest.approx(7520.0) and summary['payment_date'] == T('2026-03-11')
    assert summary['available'] == pytest.approx(4700 + 400 + 3 * 800 + 3240 + 1900)
    assert summary['coverage'] == pytest.approx(12640.0 / 7520.0)
    assert summary['covered_on'] == T('2026-03-09') and summary['shortfall'] == 0.0
    assert summary['redeemable'] == pytest.approx(12640.0 / 15040.0)


def test_leverage_after_the_shock():
    summary = run_stress(state(), crash()).summary
    # A: 600 left at 8; U at 40 x 0.81; the future at 1,600; F at 95; the cash with the stop
    gross = 4800 + 3240 + 1600 + 1900
    assert summary['gross'] == pytest.approx(gross / 15040.0)
    assert summary['commitment'] == pytest.approx((gross + 4700) / 15040.0)


def test_several_scenarios_and_gates():
    gated = Scenario('crash and gate', shocks={'F': -0.05}, classes={'equity': -0.2}, fx={'USD': -0.1},
                     volume=0.5, redemption=0.9, terms={'F': {'gate': 0.25, 'gate_level': 'investor'}})
    summary, results = run_stress(state(), [crash(), gated])
    assert list(summary.index) == ['crash', 'crash and gate']
    # F lets out 5 shares a day: 475 by Wednesday 11 instead of 1,900
    assert summary.at['crash and gate', 'available'] == pytest.approx(12640.0 - 1900.0 + 475.0)
    assert summary.at['crash and gate', 'shortfall'] == pytest.approx(0.9 * 15040.0 - 11215.0)
    assert results['crash and gate'].cash['target funds'].sum() == pytest.approx(1900.0)
    # gradual moves: the stop of A sells at 9, 400 x (8 - 9) less than in the gap
    gradual = run_stress(state(), Scenario('gradual', classes={'equity': -0.2}, gap=False))
    assert gradual.pnl.at['A', 'pnl_orders'] == pytest.approx(-2000.0 + 400.0)


def test_historical_shocks():
    prices = pd.DataFrame({'A': [100.0, 90.0, 70.0, 80.0]}, index=pd.bdate_range('2020-02-20', periods=4))
    assert historical_shocks(prices, '2020-02-20', '2020-02-24')['A'] == pytest.approx(-0.3)


def test_swing_pricing():
    """A swing of 2% above 10% of redemptions: the redeeming investors are paid 98% of the NAV."""
    swung = state()
    swung.tools = FundTools(swing_factor=0.02, swing_threshold=0.1)
    summary = run_stress(swung, crash()).summary
    assert summary['cash_due'] == pytest.approx(7520.0 * 0.98)
    assert summary['swing_benefit'] == pytest.approx(7520.0 * 0.02)
    small = run_stress(swung, Scenario('small', classes={'equity': -0.2}, shocks={'F': -0.05}, fx={'USD': -0.1},
                                       redemption=0.05)).summary
    assert small['swing_benefit'] == 0.0  # below the threshold


def test_in_kind():
    """40% of the redemptions paid with a slice of A, U and F: 3,008 of 9,940, so 30% of each."""
    in_kind = state()
    in_kind.tools = FundTools(in_kind=0.4)
    result = run_stress(in_kind, crash())
    part = 3008.0 / (4800.0 + 3240.0 + 1900.0)
    assert result.summary['in_kind'] == pytest.approx(3008.0) and result.summary['cash_due'] == pytest.approx(4512.0)
    # A, 418 shares left, still sells 100 a day; U and F are smaller by the slice
    assert result.summary['available'] == pytest.approx(4700 + 400 + 2400 + (3240 + 1900) * (1 - part))


def test_gate():
    """A gate of 20% of the NAV per dealing date: 3,008 paid on Wednesday 11, Thursday 12, and 1,504 on Friday 13."""
    result = run_stress(state(), Scenario('crash and gate', shocks={'F': -0.05}, classes={'equity': -0.2},
                                          fx={'USD': -0.1}, volume=0.5, redemption=0.5, tools={'gate': 0.2}))
    summary = result.summary
    assert summary['payment_date'] == T('2026-03-11') and summary['last_payment'] == T('2026-03-13')
    assert summary['deferred'] == pytest.approx(7520.0 - 3008.0)
    assert result.coverage.at[T('2026-03-12'), 'redemptions'] == pytest.approx(6016.0)
    # the tightest date is the last one: 14,240 available for 7,520 paid
    assert summary['coverage'] == pytest.approx(14240.0 / 7520.0)


def test_initial_margin():
    """The clearing house doubles the initial margin of 150 per contract: 150 more called, from the gain of 400."""
    margined = state()
    margined.initial_margins = pd.Series({'FUT': 150.0})
    doubled = Scenario('margins', classes={'equity': -0.2}, initial_margin=2.0)
    assert run_stress(margined, doubled).summary['margin'] == pytest.approx(400.0 - 150.0)
    # equities up 20%: the future sold loses 400, plus 150 of initial margin; 100 of excess in the account pays first
    margined.margin_excess = 100.0
    up = run_stress(margined, Scenario('up', classes={'equity': 0.2}, initial_margin=2.0))
    assert up.cash.at[T('2026-03-09'), 'margin'] == pytest.approx(-400.0 - 150.0 + 100.0)


def test_otc_collateral():
    """A swap with BANK of 1,000 of notional, worth -3 before; it loses 2% of its notional. Above a threshold of 5,
    the fund posts 15 more two days later; with a minimum transfer of 20, nothing moves."""
    otc = state()
    otc.positions = pd.concat([otc.positions, pd.Series({'SW': 1000.0})])
    otc.prices = pd.concat([otc.prices, pd.Series({'SW': 1.0})])
    otc.kinds = {'FUT': 'future', 'SW': 'swap'}
    otc.counterparties = {'SW': 'BANK'}
    otc.otc_values = pd.Series({'SW': -3.0})
    otc.agreements = {'BANK': CollateralAgreement(threshold=5.0, lag=2)}
    result = run_stress(otc, Scenario('rates', shocks={'SW': -0.02}))
    # before: -3, within the threshold; after: -23, 18 beyond it
    assert result.cash.at[T('2026-03-10'), 'collateral'] == pytest.approx(-18.0)
    otc.agreements = {'BANK': CollateralAgreement(threshold=5.0, minimum_transfer=20.0)}
    assert run_stress(otc, Scenario('rates', shocks={'SW': -0.02})).summary['collateral'] == 0.0
    otc.agreements = None  # no collateral agreement: nothing moves until the maturity
    assert 'collateral' not in run_stress(otc, Scenario('rates', shocks={'SW': -0.02})).cash


def test_repo_haircut():
    """200 A (2,000) given in repo against 1,800: A falls 20% and the haircut rises by 5 points. The lender keeps
    85% of 1,600, 1,360: the fund pays 440 the next business day."""
    repo = state()
    repo.contracts = [FinancingContract('R', 'repo', 'BANK', 'EUR', 1800.0, '2026-03-02', end='2026-06-30',
                                        security='A', quantity=200.0)]
    result = run_stress(repo, Scenario('haircut', classes={'equity': -0.2}, haircut=0.05))
    assert result.cash.at[T('2026-03-09'), 'haircuts'] == pytest.approx(-440.0)
    assert result.cash.at[T('2026-06-30'), 'financing'] == pytest.approx(-1800.0)
    assert 'haircuts' not in run_stress(repo, Scenario('calm')).cash
