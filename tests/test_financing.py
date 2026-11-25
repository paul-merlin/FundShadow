"""Repo, reverse repo and securities lending, by hand: a euro fund of 1,000 invested in a bond B at 100."""
import pandas as pd
import pytest

from fundshadow import ShareClass, run_fund
from fundshadow.financing import (FinancingContract, counterparty_exposures, financing_ladder, leverage_kinds,
                                  prepare_financing, reused_collateral)
from fundshadow.leverage import exposures, leverage
from fundshadow.portfolio import build_strategy

D = pd.bdate_range('2026-03-02', periods=10)  # Monday 2 to Friday 13 March 2026


def contracts():
    """A repo of 520 of B against 500 at 3.6% for 7 nights, from Monday 2 to Monday 9; a reverse repo lending 200
    from Tuesday 3, open, against 2 C at 99, reused; 3 B lent from Monday 2 against 1 D at 310."""
    return [FinancingContract('R1', 'repo', 'BANK1', 'EUR', 500.0, D[0], rate=0.036, end=D[5], security='B',
                              quantity=5.2),
            FinancingContract('RR', 'reverse_repo', 'BANK2', 'EUR', 200.0, D[1], collateral='C',
                              collateral_quantity=2.0, reused=True),
            FinancingContract('L', 'lending', 'BANK3', 'EUR', 0.0, D[0], security='B', quantity=3.0,
                              collateral='D', collateral_quantity=1.0)]


def fund():
    """The fund buys 10 B with its 1,000, borrows 500 in repo, reinvests 300 in B and lends 200 in reverse repo."""
    securities = pd.DataFrame({'B': 100.0, 'C': 99.0, 'D': 310.0}, index=D)
    executions_f, prices_f, currencies = prepare_financing(contracts(), D)
    trades = pd.DataFrame({'timestamp': [D[0], D[0]], 'asset': 'B', 'quantity': [10.0, 3.0], 'price': 100.0})
    executions = pd.concat([trades, executions_f], ignore_index=True)
    prices = securities[['B']].join(prices_f, how='outer')
    fx = pd.DataFrame({'EUR': 1.0}, index=D)
    strategy = build_strategy(executions, prices, fx, currencies, 'EUR', D)
    flows = pd.DataFrame({'timestamp': [D[0]], 'share_class': 'A', 'delta_shares': [10.0]})
    history = run_fund(strategy, flows, [ShareClass('A', 'EUR', initial_price=100.0)], fx, 'EUR')
    return strategy, history, securities


def test_cash_legs_and_nav():
    executions, prices, currencies = prepare_financing(contracts(), D)
    assert executions['quantity'].tolist()[:2] == pytest.approx([-500.0, 500.0])  # the repo opened and closed
    assert prices.at[D[5], 'R1'] == pytest.approx(1.0 + 0.036 * 7 / 360, rel=1e-6)
    assert currencies == {'R1': 'EUR', 'RR': 'EUR', 'L': 'EUR'}
    _, history, _ = fund()
    # the interest of the repo, 500 x 3.6% x 7 / 360 = 0.35, is the only PnL
    assert history.fund['aum'].iloc[-1] == pytest.approx(1000.0 - 0.35, rel=1e-6)


def test_leverage_with_financing():
    strategy, history, securities = fund()
    date = D[2]
    nav = history.fund.at[date, 'aum']
    table = exposures(strategy, date, kinds=leverage_kinds(contracts()), nav=nav,
                      financing=reused_collateral(contracts(), securities, date))
    # 13 B held, 1,300; the debt of the repo and the claim of the reverse repo are cash; no cash left in the fund
    assert table.at['cash in the fund currency', 'exposure'] == pytest.approx(0.0, abs=1e-9)
    result = leverage(table, nav)
    # gross: the bonds and the collateral reused, 2 C at 99
    assert result['gross_exposure'] == pytest.approx(1300.0 + 198.0)
    # commitment: the claim of 200 counts as cash, the debt nothing
    assert result['commitment_exposure'] == pytest.approx(1300.0 + 200.0 + 198.0)
    assert result['gross'] == pytest.approx(1498.0 / nav)


def test_counterparties_and_ladder():
    _, _, securities = fund()
    date = D[2]  # Wednesday 4 March: two nights of interest on the repo
    exposure = counterparty_exposures(contracts(), securities, date)
    assert exposure['BANK1'] == pytest.approx(520.0 - 500.0 * (1 + 0.036 * 2 / 360), rel=1e-9)
    assert exposure['BANK2'] == pytest.approx(200.0 - 198.0)
    assert exposure['BANK3'] == pytest.approx(300.0 - 310.0)  # over-collateralised: the borrower is exposed
    ladder = financing_ladder(contracts(), date)
    assert ladder.at[D[5], 'R1'] == pytest.approx(-500.35, rel=1e-6)
    assert ladder.at[D[3], 'RR'] == pytest.approx(200.0)  # open: on demand, the next business day
    assert 'L' not in ladder
    assert financing_ladder(contracts(), D[6]).columns.tolist() == ['RR']  # the repo has ended
    with pytest.raises(ValueError, match='kind'):
        FinancingContract('X', 'swap', 'B', 'EUR', 1.0, D[0])


def test_financing_name_clash():
    strategy, history, _ = fund()
    with pytest.raises(ValueError, match='name of a position'):
        exposures(strategy, D[2], kinds=leverage_kinds(contracts()), financing=pd.Series({'RR': 1.0}))
