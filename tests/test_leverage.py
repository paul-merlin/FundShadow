"""Leverage by hand: a euro fund of 2,000 holding a share, an index future sold, a swap, a CDS sold and a forward."""
import numpy as np
import pandas as pd
import pytest

from fundshadow.leverage import (BASE_CASH, check_exemptions, check_hedges, duration_netting, exposures, leverage,
                                 leverage_history, swap_signs)
from fundshadow.portfolio import build_strategy

DATES = pd.bdate_range('2026-03-02', periods=2)
D0, D1 = DATES


def fund():
    """At D0: 100 A at 10; 1 future sold at 700 (price x multiplier); 500 of notional of a swap and 300 of a CDS
    sold, both at 1; a forward buying 100 dollars (leg priced 0.98 in dollars, the dollar at 0.9 euro) against 90
    euros (leg priced 0.99). At D1 the swap is worth 1.02 (+10), the CDS 0.99 (-3): the NAV is 2,007."""
    prices = pd.DataFrame({'A': 10.0, 'FUT': 700.0, 'SW': [1.0, 1.02], 'CDS': [1.0, 0.99], 'USD_FWD': 0.98,
                           'EUR_FWD': 0.99}, index=DATES)
    fx = pd.DataFrame({'EUR': 1.0, 'USD': 0.9}, index=DATES)
    executions = pd.DataFrame({
        'timestamp': D0, 'asset': ['A', 'FUT', 'SW', 'CDS', 'USD_FWD', 'EUR_FWD'],
        'quantity': [100.0, -1.0, 500.0, 300.0, 100.0, -90.0], 'price': [10.0, 700.0, 1.0, 1.0, 0.98, 0.99],
        'settlement_currency': 'EUR', 'fx': [1.0, 1.0, 1.0, 1.0, 0.9, 1.0]})
    currencies = {'USD_FWD': 'USD'}
    strategy = build_strategy(executions, prices, fx, currencies, 'EUR', DATES)
    options = dict(kinds={'FUT': 'future', 'SW': 'swap', 'CDS': 'cds_sold', 'USD_FWD': 'forward_leg',
                          'EUR_FWD': 'forward_leg'},
                   fund_currency='EUR', currencies=currencies, fx=fx, hedge={'A': 'equities', 'FUT': 'equities'})
    return strategy, options


def test_exposures():
    strategy, options = fund()
    table = exposures(strategy, D1, nav=2007.0, **options)
    assert table['exposure'].drop(BASE_CASH).to_dict() == pytest.approx(
        {'A': 1000.0, 'FUT': -700.0, 'SW': 500.0, 'CDS': 300.0, 'USD_FWD': 90.0, 'EUR_FWD': 0.0})
    # the cash actually held: the NAV less the market values (the future margined, the swap and the CDS at their
    # value, the forward at the value of its two legs)
    assert table.at[BASE_CASH, 'exposure'] == pytest.approx(2007.0 - (1000.0 + 10.0 - 3.0 + 88.2 - 89.1))
    assert table.at['USD_FWD', 'underlying'] == 'USD'
    bought = exposures(strategy, D1, **{**options, 'kinds': {**options['kinds'], 'CDS': 'cds_bought'}})
    assert bought.at['CDS', 'exposure'] == pytest.approx(-300.0)
    with pytest.raises(ValueError, match='option'):
        exposures(strategy, D1, **{**options, 'kinds': {**options['kinds'], 'A': 'option'}})


def test_leverage():
    strategy, options = fund()
    table = exposures(strategy, D1, nav=2007.0, **options)
    cash = table.at[BASE_CASH, 'exposure']
    result = leverage(table, 2007.0)
    assert result['gross_exposure'] == pytest.approx(1000 + 700 + 500 + 300 + 90)
    # the future hedges the share: 300 net
    assert result['commitment_exposure'] == pytest.approx(300 + 500 + 300 + 90 + cash)
    assert leverage(table, 2007.0, commitment_cash=False)['commitment_exposure'] == pytest.approx(1190.0)
    # UCITS: the future offset by the share, the other derivatives in full
    assert result['ucits_exposure'] == pytest.approx(890.0)
    assert result['gross'] == pytest.approx(2590.0 / 2007.0)
    # without the hedging set, the future counts in full; an exempted swap does not count
    loose = exposures(strategy, D1, nav=2007.0, **{**options, 'hedge': None, 'exempt': ['SW']})
    assert leverage(loose, 2007.0)['commitment_exposure'] == pytest.approx(1000 + 700 + 300 + 90 + cash)
    assert leverage(loose, 2007.0)['ucits_exposure'] == pytest.approx(700 + 300 + 90)


def test_netting_and_options():
    """The future given on the share A, with the exposure supplied, as for an option (its delta-equivalent): it
    nets with the share."""
    strategy, options = fund()
    table = exposures(strategy, D1, overrides=pd.Series({'FUT': -400.0}), underlying={'FUT': 'A'},
                      **{**options, 'hedge': None})
    assert table.at['FUT', 'exposure'] == -400.0
    result = leverage(table, 2007.0, commitment_cash=False)
    assert result['commitment_exposure'] == pytest.approx(600 + 500 + 300 + 90)
    # UCITS: a derivative over-hedging the share counts for the excess only
    over = exposures(strategy, D1, overrides=pd.Series({'FUT': -1300.0}), underlying={'FUT': 'A'},
                     **{**options, 'hedge': None})
    assert leverage(over, 2007.0)['ucits_exposure'] == pytest.approx(300 + 500 + 300 + 90)


def test_history():
    strategy, options = fund()
    nav = pd.Series([2000.0, 2007.0], index=DATES)
    history = leverage_history(strategy, nav, **options)
    assert history.at[D1, 'gross'] == pytest.approx(2590.0 / 2007.0)
    assert history.at[D0, 'ucits_exposure'] == pytest.approx(890.0)


def test_duration_netting():
    """In duration-equivalent: +100 and -30 at 1 year, -50 at 5 years, -40 at 20 years. Within the first bucket 70
    long are left; 50 netted with the second bucket count 40%, 20 netted with the last one 100%, 20 are left."""
    assert duration_netting([100.0, -30.0, -50.0, -40.0], [1.0, 1.5, 5.0, 20.0]) == pytest.approx(
        0.4 * 50 + 1.0 * 20 + 20)
    # one bucket apart: 75%
    assert duration_netting([100.0, -100.0], [1.0, 10.0]) == pytest.approx(75.0)
    assert duration_netting([100.0, -100.0], [3.0, 6.0]) == pytest.approx(0.0)
    # the swap, of duration 4 and maturity 5 years, for a target duration of 5: 500 x 4 / 5 = 400
    strategy, options = fund()
    table = exposures(strategy, D1, nav=2007.0, durations={'SW': 4.0}, maturities={'SW': 5.0}, **options)
    netted = leverage(table, 2007.0, target_duration=5.0)
    assert netted['ucits_exposure'] == pytest.approx(890.0 - 500.0 + 400.0)
    assert leverage(table, 2007.0)['ucits_exposure'] == pytest.approx(890.0)  # without a target duration


def test_cds_swaps_and_financing():
    strategy, options = fund()
    above = exposures(strategy, D1, reference_values={'CDS': 1.05}, **options)
    assert above.at['CDS', 'exposure'] == pytest.approx(315.0)  # the reference asset above the notional
    below = exposures(strategy, D1, reference_values={'CDS': 0.9}, **options)
    assert below.at['CDS', 'exposure'] == pytest.approx(300.0)
    bought = exposures(strategy, D1, reference_values={'CDS': 0.9},
                       **{**options, 'kinds': {**options['kinds'], 'CDS': 'cds_bought'}})
    assert bought.at['CDS', 'exposure'] == pytest.approx(-270.0)

    class Payer:
        asset, receive = 'SW', 'floating'
    assert swap_signs([Payer()]) == {'SW': -1.0}
    payer = exposures(strategy, D1, signs=swap_signs([Payer()]), **options)
    assert payer.at['SW', 'exposure'] == pytest.approx(-500.0)

    base = leverage(exposures(strategy, D1, nav=2007.0, **options), 2007.0)
    repo = leverage(exposures(strategy, D1, nav=2007.0, financing=pd.Series({'repo reinvested': 200.0}),
                              **options), 2007.0)
    assert (repo - base)[['gross_exposure', 'commitment_exposure', 'ucits_exposure']].tolist() == pytest.approx(
        [200.0] * 3)


def test_overdraft_and_exemptions():
    strategy, options = fund()
    # a NAV of 1,000: the cash is an overdraft of 6.1, a borrowing already reinvested in the positions
    table = exposures(strategy, D1, nav=1000.0, **options)
    assert table.at[BASE_CASH, 'exposure'] == pytest.approx(-6.1)
    assert leverage(table, 1000.0)['commitment_exposure'] == pytest.approx(300 + 500 + 300 + 90)
    covered = check_exemptions(exposures(strategy, D1, nav=2007.0, exempt=['SW'], **options))
    assert covered['exempt_exposure'] == 500.0 and covered['covered']
    assert not check_exemptions(exposures(strategy, D1, nav=1000.0, exempt=['SW'], **options))['covered']


def hedged_fund():
    """60 days: A moves, the future is worth 70 times A. 100 A against 1 future sold: 30% of the risk is left."""
    dates = pd.bdate_range('2026-01-05', periods=60)
    a = 10.0 + np.sin(np.arange(60) / 3.0) + np.arange(60) * 0.01
    prices = pd.DataFrame({'A': a, 'FUT': 70.0 * a, 'B': 20.0 + np.cos(np.arange(60) / 2.0)}, index=dates)
    fx = pd.DataFrame({'EUR': 1.0}, index=dates)
    executions = pd.DataFrame({'timestamp': dates[0], 'asset': ['A', 'FUT', 'B'], 'quantity': [100.0, -1.0, 50.0],
                               'price': [a[0], 70.0 * a[0], 21.0]})
    return build_strategy(executions, prices, fx, {}, 'EUR', dates), dates


def test_check_hedges():
    strategy, dates = hedged_fund()
    kinds = {'FUT': 'future'}
    table = exposures(strategy, dates[-1], kinds=kinds, hedge={'A': 'equity', 'FUT': 'equity'})
    checked = check_hedges(table, strategy, dates[-1], {'A': 'equity', 'FUT': 'equity'})
    assert checked.at['equity', 'risk_reduction'] == pytest.approx(0.7)
    assert checked.at['equity', 'stress_reduction'] == pytest.approx(0.7)
    assert checked.at['equity', 'passes']
    assert not check_hedges(table, strategy, dates[-1], {'A': 'equity', 'FUT': 'credit'}).at['equity', 'passes']
    # a "hedge" by a share that does not move with A: no reduction of risk
    loose = exposures(strategy, dates[-1], kinds=kinds, hedge={'A': 'pair', 'B': 'pair'})
    assert not check_hedges(loose, strategy, dates[-1], {'A': 'equity', 'B': 'equity'}).at['pair', 'passes']
