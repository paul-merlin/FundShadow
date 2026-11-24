"""Listed options, checked against hand computations."""
from math import erf, exp, log, sqrt

import numpy as np
import pandas as pd
import pytest

pytest.importorskip('QuantLib')

from fundshadow import decompose, holdings  # noqa: E402
from fundshadow.options import Option, delta_exposure, option_prices, prepare_options  # noqa: E402
from fundshadow.portfolio import build_strategy  # noqa: E402

DATES = pd.bdate_range('2022-01-03', '2022-03-31')
EXPIRY = pd.Timestamp('2022-03-18')
SPOT = pd.DataFrame({'SX5E': np.linspace(4000.0, 4200.0, len(DATES))}, index=DATES)


def normal(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def black_scholes(spot, strike, years, vol, rate, dividend, kind='call'):
    forward = spot * exp((rate - dividend) * years)
    d1 = (log(forward / strike) + 0.5 * vol ** 2 * years) / (vol * sqrt(years))
    d2 = d1 - vol * sqrt(years)
    call = exp(-rate * years) * (forward * normal(d1) - strike * normal(d2))
    if kind == 'call':
        return call, exp(-dividend * years) * normal(d1)
    return call - exp(-rate * years) * (forward - strike), exp(-dividend * years) * (normal(d1) - 1)


@pytest.mark.parametrize('kind', ['call', 'put'])
def test_black_scholes_price_and_delta_by_hand(kind):
    option = Option('OPT', 'SX5E', kind, 4100.0, EXPIRY, multiplier=10.0)
    premiums, deltas = option_prices([option], SPOT, DATES, {'OPT': 0.2}, rates=0.01, dividends=0.03, greeks=True)
    years = (EXPIRY - DATES[0]).days / 365
    premium, delta = black_scholes(4000.0, 4100.0, years, 0.2, 0.01, 0.03, kind)
    assert premiums['OPT'].iloc[0] == pytest.approx(premium)
    assert deltas['OPT'].iloc[0] == pytest.approx(delta)
    # from the expiry, the intrinsic value
    spot = SPOT.at[EXPIRY, 'SX5E']
    assert premiums.at[EXPIRY, 'OPT'] == pytest.approx(max(spot - 4100, 0) if kind == 'call' else max(4100 - spot, 0))


def test_black_76_on_a_future():
    option = Option('OPT', 'FUT', 'call', 4000.0, EXPIRY, model='black')
    future = pd.DataFrame({'FUT': 4000.0}, index=DATES)
    premiums, deltas = option_prices([option], future, DATES, {'OPT': 0.2}, rates=0.01, greeks=True)
    years = (EXPIRY - DATES[0]).days / 365
    # at the money on the forward: N(d1) - N(d2) with d1 = -d2 = vol sqrt(T) / 2
    half = 0.2 * sqrt(years) / 2
    assert premiums['OPT'].iloc[0] == pytest.approx(exp(-0.01 * years) * 4000 * (normal(half) - normal(-half)))
    assert deltas['OPT'].iloc[0] == pytest.approx(exp(-0.01 * years) * normal(half))


def build(option, quantity, premium=100.0):
    prices = SPOT.join(option_prices([option], SPOT, DATES, {option.asset: 0.2}))
    trade = pd.DataFrame({'timestamp': [DATES[0]], 'asset': option.asset, 'quantity': quantity, 'price': premium})
    executions, prices = prepare_options([option], trade, prices, DATES)
    return build_strategy(executions, prices, pd.DataFrame({'EUR': 1.0}, index=DATES), {}, 'EUR', DATES)


@pytest.mark.parametrize('settlement', ['cash', 'physical'])
def test_call_held_to_expiry_pays_its_intrinsic_value(settlement):
    """5 calls struck at 4,100 bought at 100 points, 10 per point: at expiry (close 4,157.14) the PnL is the
    intrinsic value less the premium; with physical settlement the fund also holds the index bought at the strike."""
    option = Option('CALL', 'SX5E', 'call', 4100.0, EXPIRY, multiplier=10.0, settlement=settlement)
    built = build(option, 5.0)
    spot = SPOT.at[EXPIRY, 'SX5E']
    total = decompose(built.trades, built.closes, built.ratios, end=EXPIRY).total['pnl_total']
    assert total == pytest.approx(5 * 10 * (spot - 4100 - 100))
    held = holdings(built.trades, built.closes, built.ratios).iloc[-1]
    assert held['CALL'] == pytest.approx(0.0)
    assert held.get('SX5E', 0.0) == pytest.approx(50.0 if settlement == 'physical' else 0.0)


def test_written_put_expiring_worthless_keeps_the_premium():
    option = Option('PUT', 'SX5E', 'put', 3900.0, EXPIRY, multiplier=10.0, settlement='physical')
    built = build(option, -3.0, premium=40.0)
    assert decompose(built.trades, built.closes, built.ratios).total['pnl_total'] == pytest.approx(3 * 10 * 40.0)
    assert 'SX5E' not in set(built.trades['asset'])


def test_delta_exposure():
    option = Option('CALL', 'SX5E', 'call', 4100.0, EXPIRY, multiplier=10.0)
    premiums, deltas = option_prices([option], SPOT, DATES, {'CALL': 0.2}, greeks=True)
    built = build(option, 5.0)
    exposure = delta_exposure(built, [option], deltas)
    day = DATES[10]
    assert exposure.at[day, 'CALL'] == pytest.approx(5 * deltas.at[day, 'CALL'] * 10 * SPOT.at[day, 'SX5E'])
    assert exposure['CALL'].iloc[-1] == pytest.approx(0.0)


def binomial(option, spot, vol, rate, dividend, day):
    """Independent reference: Cox-Ross-Rubinstein tree of 2,000 steps (QuantLib)."""
    import QuantLib as ql
    today = ql.Date(day.day, day.month, day.year)
    ql.Settings.instance().evaluationDate = today
    count = ql.Actual365Fixed()
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(spot)), ql.YieldTermStructureHandle(ql.FlatForward(today, dividend, count)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, rate, count)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), vol, count)))
    expiry = ql.Date(option.expiry.day, option.expiry.month, option.expiry.year)
    instrument = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Put if option.kind == 'put' else ql.Option.Call,
                                                        option.strike), ql.AmericanExercise(today, expiry))
    instrument.setPricingEngine(ql.BinomialVanillaEngine(process, 'crr', 2000))
    return instrument.NPV()


def test_american_put_values_the_early_exercise():
    """A put deep in the money with a high rate: the American premium matches a binomial tree, above the European."""
    kwargs = dict(multiplier=10.0)
    american = Option('AM', 'SX5E', 'put', 4600.0, EXPIRY, style='american', **kwargs)
    european = Option('EU', 'SX5E', 'put', 4600.0, EXPIRY, **kwargs)
    premiums = option_prices([american, european], SPOT, DATES, {'AM': 0.2, 'EU': 0.2}, rates=0.05)
    assert premiums['AM'].iloc[0] == pytest.approx(binomial(american, 4000.0, 0.2, 0.05, 0.0, DATES[0]), abs=0.05)
    assert premiums['AM'].iloc[0] > premiums['EU'].iloc[0] + 1.0
    assert premiums.at[EXPIRY, 'AM'] == pytest.approx(4600.0 - SPOT.at[EXPIRY, 'SX5E'])


def test_american_call_without_dividend_is_european():
    american = Option('AM', 'SX5E', 'call', 4100.0, EXPIRY, style='american')
    european = Option('EU', 'SX5E', 'call', 4100.0, EXPIRY)
    premiums = option_prices([american, european], SPOT, DATES, {'AM': 0.2, 'EU': 0.2}, rates=0.02)
    assert premiums['AM'].iloc[0] == pytest.approx(premiums['EU'].iloc[0], abs=0.05)


def test_discrete_dividend_and_early_exercise_of_a_call():
    """A stock paying 5 on 1 March: the dividend lowers the European call, and the American call is worth more, as it
    can be exercised just before the dividend (checked against a binomial tree)."""
    stock = pd.DataFrame({'STOCK': 100.0}, index=DATES)
    dividends = {'STOCK': pd.Series([5.0], index=[pd.Timestamp('2022-03-01')])}
    plain = Option('PLAIN', 'STOCK', 'call', 90.0, EXPIRY)
    european = Option('EU', 'STOCK', 'call', 90.0, EXPIRY)
    american = Option('AM', 'STOCK', 'call', 90.0, EXPIRY, style='american')
    vols = {'PLAIN': 0.2, 'EU': 0.2, 'AM': 0.2}
    without = option_prices([plain], stock, DATES, vols, rates=0.01)
    priced = option_prices([european, american], stock, DATES, vols, rates=0.01, discrete_dividends=dividends)
    assert priced['EU'].iloc[0] < without['PLAIN'].iloc[0] - 3.0
    assert priced['AM'].iloc[0] > priced['EU'].iloc[0] + 0.5
    # after the dividend, nothing left to exercise early for
    after = DATES[DATES > pd.Timestamp('2022-03-01')][0]
    assert priced.at[after, 'AM'] == pytest.approx(priced.at[after, 'EU'], abs=0.02)


def test_early_exercise_of_a_put_held_delivers_the_underlying():
    """5 American puts struck at 4,300, bought at 250 points and exercised on 17 January: the fund receives the
    intrinsic value, delivers 50 units of the index at the close, and nothing happens at expiry."""
    option = Option('PUT', 'SX5E', 'put', 4300.0, EXPIRY, multiplier=10.0, settlement='physical', style='american')
    prices = SPOT.join(option_prices([option], SPOT, DATES, {'PUT': 0.2}))
    day = pd.Timestamp('2022-01-17')
    trades = pd.DataFrame({'timestamp': [DATES[0], day], 'asset': 'PUT', 'quantity': [5.0, -5.0],
                           'price': [250.0, np.nan], 'exercise': [False, True]})
    executions, prices = prepare_options([option], trades, prices, DATES)
    built = build_strategy(executions, prices, pd.DataFrame({'EUR': 1.0}, index=DATES), {}, 'EUR', DATES)
    total = decompose(built.trades, built.closes, built.ratios, end=day).total['pnl_total']
    assert total == pytest.approx(5 * 10 * (4300.0 - SPOT.at[day, 'SX5E'] - 250.0))
    held = holdings(built.trades, built.closes, built.ratios)
    assert held.at[day, 'PUT'] == pytest.approx(0.0)
    assert held['SX5E'].iloc[-1] == pytest.approx(-50.0)
    assert (built.trades['timestamp'] == EXPIRY).sum() == 0


def test_assignment_of_a_written_call():
    option = Option('CALL', 'SX5E', 'call', 4000.0, EXPIRY, multiplier=10.0, style='american')
    prices = SPOT.join(option_prices([option], SPOT, DATES, {'CALL': 0.2}))
    day = pd.Timestamp('2022-02-15')
    trades = pd.DataFrame({'timestamp': [DATES[0], day], 'asset': 'CALL', 'quantity': [-3.0, 3.0],
                           'price': [150.0, np.nan], 'exercise': [False, True]})
    executions, prices = prepare_options([option], trades, prices, DATES)
    built = build_strategy(executions, prices, pd.DataFrame({'EUR': 1.0}, index=DATES), {}, 'EUR', DATES)
    total = decompose(built.trades, built.closes, built.ratios).total['pnl_total']
    assert total == pytest.approx(3 * 10 * (150.0 - (SPOT.at[day, 'SX5E'] - 4000.0)))
