"""Credit default swaps, checked against hand computations."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip('QuantLib')

from fundshadow import decompose, holdings  # noqa: E402
from fundshadow.credit import CreditDefaultSwap, prepare_cds  # noqa: E402
from fundshadow.portfolio import build_strategy  # noqa: E402
from fundshadow.swaps import ZeroCurve  # noqa: E402

DATES = pd.bdate_range('2022-01-03', '2024-01-31')
CURVE = ZeroCurve(pd.DataFrame({1.0: 0.01, 10.0: 0.01}, index=DATES))
SPREADS = pd.Series(0.015, index=DATES)
MATURITY, START = pd.Timestamp('2023-12-20'), pd.Timestamp('2021-12-20')
NOTIONAL = 10_000_000.0


def cds(side='sell', coupon=0.01, credit_event=None):
    return CreditDefaultSwap('CDS', MATURITY, side, coupon, start=START, spreads=SPREADS, credit_event=credit_event)


def test_premiums_by_hand():
    # the first premium, paid on Monday 21 March 2022 (20 March is a Sunday), accrues from 20 December to the
    # payment date: 91 days
    premiums = cds().premiums
    assert premiums.index[0] == pd.Timestamp('2022-03-21')
    assert premiums.iloc[0] == pytest.approx(100 * 0.01 * 91 / 360)
    assert premiums.index[-1] == MATURITY and len(premiums) == 8


def test_value_by_the_credit_triangle():
    """At the par spread the CDS is worth nothing. With a coupon of 100 bp on a spread of 150 bp, the seller of
    protection is worth about (coupon - spread) times the risky annuity, with a hazard rate of spread / (1 - R)."""
    day = DATES[0]
    assert cds(coupon=0.015).value(day, CURVE, 0.015) == pytest.approx(0.0, abs=1e-6)
    hazard = 0.015 / 0.6
    premiums = cds().premiums
    years = (premiums.index - day).days.to_numpy() / 365
    fractions = premiums.to_numpy() / 100 / 0.01
    annuity = (fractions * np.exp(-(0.01 + hazard) * years)).sum()
    seller = cds().value(day, CURVE, 0.015)
    assert seller == pytest.approx(100 * (0.01 - 0.015) * annuity, rel=0.03)
    assert cds('buy').value(day, CURVE, 0.015) == pytest.approx(-seller)


def run(contract, executions):
    executions, prices, corporate = prepare_cds([contract], executions, DATES, CURVE)
    return build_strategy(executions, prices, pd.DataFrame({'EUR': 1.0}, index=DATES), {}, 'EUR', DATES, corporate)


def test_protection_sold_to_maturity_earns_the_upfront_and_the_premiums():
    """Sold on 3 January 2022, receiving the upfront: the PnL is what was received, upfront and premiums."""
    contract = cds()
    upfront = contract.value(DATES[0], CURVE, 0.015)  # negative: paid by the fund
    built = run(contract, pd.DataFrame({'timestamp': [DATES[0]], 'asset': 'CDS', 'quantity': NOTIONAL,
                                        'price': upfront}))
    total = decompose(built.trades, built.closes, built.ratios).total
    assert total['pnl_execution'] == pytest.approx(0.0, abs=1e-6)
    assert total['pnl_total'] == pytest.approx(NOTIONAL * (contract.premiums.sum() - upfront) / 100)
    assert holdings(built.trades, built.closes, built.ratios)['CDS'].iloc[-1] == pytest.approx(0.0, abs=1e-6)


def test_credit_event():
    """A credit event on 15 September 2022, with a recovery of 30% at the auction: the seller of protection pays 70
    per 100, after the premiums of March and June; the buyer receives them."""
    event = (pd.Timestamp('2022-09-15'), 0.3)
    for side, sign in (('sell', 1.0), ('buy', -1.0)):
        contract = cds(side, credit_event=event)
        built = run(contract, pd.DataFrame({'timestamp': [DATES[0]], 'asset': 'CDS', 'quantity': NOTIONAL}))
        premiums = contract.premiums[contract.premiums.index < event[0]].sum()
        total = decompose(built.trades, built.closes, built.ratios).total['pnl_total']
        assert total == pytest.approx(sign * NOTIONAL * (premiums - 70.0) / 100)
        assert holdings(built.trades, built.closes, built.ratios)['CDS'].iloc[-1] == pytest.approx(0.0, abs=1e-6)
