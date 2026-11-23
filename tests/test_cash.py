"""Cash accounts, checked against hand computations."""
import numpy as np
import pandas as pd
import pytest

from fundshadow import decompose, holdings
from fundshadow.cash import CashAccount, account_prices, exposures, transfer_executions
from fundshadow.portfolio import build_strategy

DATES = pd.bdate_range('2022-07-15', '2022-10-31')
ESTR = pd.Series(0.02, index=DATES)
AMOUNT = 1_000_000.0


def test_index_compounds_over_calendar_days():
    """ESTR - 10 bp: from Friday 15 to Monday 18 July 2022, the rate of Friday applies over three nights."""
    account = CashAccount('MARGIN', 'EUR', 'BROKER', kind='margin', rates=ESTR, spread=-0.001)
    index = account.index(DATES[:3])
    assert index.iloc[1] == pytest.approx(1 + 0.019 * 3 / 360)
    assert index.iloc[2] == pytest.approx((1 + 0.019 * 3 / 360) * (1 + 0.019 / 360))
    # a weekly valuation compounds the daily rates in between
    weekly = account.index(DATES[DATES.day_of_week == 4])
    assert weekly.iloc[1] == pytest.approx(index.iloc[1] * (1 + 0.019 / 360) ** 4)


def strategy(accounts, transfers, executions=None, fx=None, defaults=None):
    fx = pd.DataFrame({'EUR': 1.0}, index=DATES) if fx is None else fx
    prices = account_prices(accounts, DATES, defaults)
    currencies = {account.name: account.currency for account in accounts}
    moves = transfer_executions(accounts, transfers, prices)
    executions = moves if executions is None else pd.concat([executions, moves], ignore_index=True)
    return build_strategy(executions, prices, fx, currencies, 'EUR', DATES)


def transfer(date, source, destination, amount):
    return pd.DataFrame({'timestamp': [pd.Timestamp(date)], 'source': source, 'destination': destination,
                         'amount': amount})


def test_margin_deposit_earns_its_interest():
    """A margin of 1M EUR paid on 15 July and returned with its interest on 14 October: the interest is a holding
    PnL, and the transfers carry no execution PnL."""
    account = CashAccount('MARGIN', 'EUR', 'BROKER', kind='margin', rates=ESTR, spread=-0.001)
    index = account.index(DATES)
    growth = index[pd.Timestamp('2022-10-14')]
    transfers = pd.concat([transfer('2022-07-15', 'EUR', 'MARGIN', AMOUNT),
                           transfer('2022-10-14', 'MARGIN', 'EUR', AMOUNT * growth)])
    built = strategy([account], transfers)
    total = decompose(built.trades, built.closes, built.ratios).total
    assert total['pnl_total'] == pytest.approx(AMOUNT * (growth - 1))
    assert total['pnl_execution'] == pytest.approx(0.0, abs=1e-6)
    assert holdings(built.trades, built.closes, built.ratios)['MARGIN'].iloc[-1] == pytest.approx(0.0, abs=1e-6)


def test_margin_in_a_foreign_currency_keeps_the_exchange_rate_risk():
    """1M USD bought and moved to a USD margin account without interest: the PnL is the change of the dollar, as if
    the dollars had stayed on the fund's USD balance."""
    fx = pd.DataFrame({'EUR': 1.0, 'USD': np.linspace(0.90, 0.95, len(DATES))}, index=DATES)
    account = CashAccount('MARGIN_USD', 'USD', 'BROKER', kind='margin')
    bought = pd.DataFrame({'timestamp': [DATES[0]], 'asset': 'USD', 'quantity': AMOUNT, 'price': 0.90})
    built = strategy([account], transfer(DATES[0], 'USD', 'MARGIN_USD', AMOUNT), bought, fx)
    held = holdings(built.trades, built.closes, built.ratios).iloc[-1]
    assert held['USD'] == pytest.approx(0.0, abs=1e-6)
    assert held['MARGIN_USD'] == pytest.approx(AMOUNT)
    total = decompose(built.trades, built.closes, built.ratios).total
    assert total['pnl_total'] == pytest.approx(AMOUNT * 0.05)


def test_default_of_a_counterparty_hits_only_the_unprotected_cash():
    """1M EUR on a margin account and 1M EUR of segregated collateral with the same broker, which defaults on
    1 September with a recovery of 40%."""
    margin = CashAccount('MARGIN', 'EUR', 'BROKER', kind='margin')
    collateral = CashAccount('COLLATERAL', 'EUR', 'BROKER', kind='collateral', protected=True)
    transfers = pd.concat([transfer(DATES[0], 'EUR', 'MARGIN', AMOUNT),
                           transfer(DATES[0], 'EUR', 'COLLATERAL', AMOUNT)])
    built = strategy([margin, collateral], transfers, defaults={'BROKER': ('2022-09-01', 0.4)})
    assert decompose(built.trades, built.closes, built.ratios).total['pnl_total'] == pytest.approx(-0.6 * AMOUNT)
    aum = pd.Series(10 * AMOUNT, index=DATES)
    exposure = exposures(built, [margin, collateral], aum)
    before = exposure.loc[pd.Timestamp('2022-08-31')]
    assert before[('balance', 'COLLATERAL')] == pytest.approx(AMOUNT)
    assert before[('at_risk', 'BROKER')] == pytest.approx(AMOUNT)
    assert before[('ratio', 'BROKER')] == pytest.approx(0.1)
    assert exposure.loc[pd.Timestamp('2022-09-01'), ('at_risk', 'BROKER')] == pytest.approx(0.4 * AMOUNT)


def test_a_transfer_must_stay_in_one_currency():
    account = CashAccount('MARGIN_USD', 'USD', 'BROKER', kind='margin')
    with pytest.raises(ValueError, match='one currency'):
        strategy([account], transfer(DATES[0], 'EUR', 'MARGIN_USD', AMOUNT))
