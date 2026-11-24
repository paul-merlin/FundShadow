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


def cds(side='sell', coupon=0.01, credit_events=None, **kwargs):
    return CreditDefaultSwap('CDS', MATURITY, side, coupon, start=START, spreads=SPREADS, credit_events=credit_events,
                             **kwargs)


def test_premiums_by_hand():
    # the first premium, paid on Monday 21 March 2022 (20 March is a Sunday), accrues from 20 December to the
    # payment date: 91 days
    premiums = cds().premiums
    assert premiums.index[0] == pd.Timestamp('2022-03-21')
    assert premiums.iloc[0] == pytest.approx(100 * 0.01 * 91 / 360)
    assert premiums.index[-1] == MATURITY and len(premiums) == 8


def test_value_by_the_credit_triangle():
    """At the quoted spread, the CDS is worth its accrued premium only: 15 days on 3 January, from 20 December to
    the step-in date (ISDA standard model). With a coupon of 100 bp on a spread of 150 bp, the seller of protection
    is worth about (coupon - spread) times the risky annuity, with a hazard rate of spread / (1 - R)."""
    day = DATES[0]
    assert cds(coupon=0.015).accrued(day) == pytest.approx(1.5 * 15 / 360)
    assert cds(coupon=0.015).value(day, CURVE, 0.015) == pytest.approx(1.5 * 15 / 360, abs=1e-4)
    hazard = 0.015 / 0.6
    premiums = cds().premiums
    years = (premiums.index - day).days.to_numpy() / 365
    fractions = premiums.to_numpy() / 100 / 0.01
    annuity = (fractions * np.exp(-(0.01 + hazard) * years)).sum()
    seller = cds().value(day, CURVE, 0.015)
    # net of its accrued premium
    assert seller - cds().accrued(day) == pytest.approx(100 * (0.01 - 0.015) * annuity, rel=0.03)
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
    """A credit event settled on 15 September 2022, with a recovery of 30% at the auction: the seller of protection
    pays 70 per 100 and receives the premium accrued since 20 June, the day of the event included (88
    days), after the premiums of March and June;
    the buyer receives them."""
    event = (pd.Timestamp('2022-09-15'), 0.3)
    accrued = 100 * 0.01 * 88 / 360
    for side, sign in (('sell', 1.0), ('buy', -1.0)):
        contract = cds(side, credit_events=event)
        assert contract.accrued(event[0]) == pytest.approx(accrued)
        built = run(contract, pd.DataFrame({'timestamp': [DATES[0]], 'asset': 'CDS', 'quantity': NOTIONAL}))
        premiums = contract.premiums[contract.premiums.index < event[0]].sum()
        total = decompose(built.trades, built.closes, built.ratios).total['pnl_total']
        assert total == pytest.approx(sign * NOTIONAL * (premiums - 70.0 + accrued) / 100)
        assert holdings(built.trades, built.closes, built.ratios)['CDS'].iloc[-1] == pytest.approx(0.0, abs=1e-6)


def index_cds(side='sell', **kwargs):
    return cds(side, entities=125, **kwargs)


def test_index_without_event_is_a_single_name():
    day = DATES[10]
    assert index_cds().value(day, CURVE, 0.015) == pytest.approx(cds().value(day, CURVE, 0.015))


def test_index_credit_events():
    """iTraxx Europe sold at the spread of its coupon. Two names default, recoveries 30% and 50%: each settles its
    share of the notional left (1/125, then 1/124), with its accrued premium, and the premiums are then paid on the
    notional left."""
    events = [(pd.Timestamp('2022-09-15'), 0.3), (pd.Timestamp('2023-02-01'), 0.5)]
    for side, sign in (('sell', 1.0), ('buy', -1.0)):
        contract = index_cds(side, coupon=0.015, credit_events=events)
        upfront = contract.value(DATES[0], CURVE, 0.015)
        built = run(contract, pd.DataFrame({'timestamp': [DATES[0]], 'asset': 'CDS', 'quantity': NOTIONAL,
                                            'price': upfront}))
        left, expected = 1.0, 0.0
        names = 125
        premiums = contract.premiums
        for k, (date, recovery) in enumerate(events + [(MATURITY + pd.Timedelta(days=1), None)]):
            before = events[k - 1][0] if k else pd.Timestamp('2000-01-01')
            paid = premiums[(premiums.index >= before) & (premiums.index < date)].sum()
            expected += sign * left * paid
            if recovery is not None:
                share = left / names
                expected += sign * share * (-(100 - 100 * recovery) + contract.accrued(date))
                left, names = left - share, names - 1
        total = decompose(built.trades, built.closes, built.ratios).total['pnl_total']
        assert total == pytest.approx(NOTIONAL * (expected - upfront) / 100)
        held = holdings(built.trades, built.closes, built.ratios)['CDS']
        assert held.loc['2022-10-03'] == pytest.approx(NOTIONAL * 124 / 125)
        assert held.loc['2023-03-01'] == pytest.approx(NOTIONAL * 123 / 125)
        assert held.iloc[-1] == pytest.approx(0.0, abs=1e-6)


def test_index_quoted_in_price():
    """CDX High Yield bought (protection sold) at 102 and sold at 103 two weeks later, coupon 500 bp: the gain is
    the point of price and the premium accrued meanwhile, paid and received with the price."""
    prices = pd.Series(102.0, index=DATES[DATES < '2022-02-01']).reindex(DATES, fill_value=103.0)
    contract = CreditDefaultSwap('CDS', MATURITY, 'sell', 0.05, start=START, entities=100, prices=prices)
    entry, exit_ = pd.Timestamp('2022-01-18'), pd.Timestamp('2022-02-01')
    assert contract.value_from_price(entry, 102.0) == pytest.approx(2.0 + 5.0 * 30 / 360)
    values = [contract.value_from_price(entry, 102.0), contract.value_from_price(exit_, 103.0)]
    built = run(contract, pd.DataFrame({'timestamp': [entry, exit_], 'asset': 'CDS',
                                        'quantity': [NOTIONAL, -NOTIONAL], 'price': values}))
    total = decompose(built.trades, built.closes, built.ratios).total
    assert total['pnl_execution'] == pytest.approx(0.0, abs=1e-6)
    assert total['pnl_total'] == pytest.approx(NOTIONAL * (1.0 + 5.0 * 14 / 360) / 100)
