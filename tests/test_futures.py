"""Futures and their margins, checked against hand computations."""
import numpy as np
import pandas as pd
import pytest

from fundshadow import decompose, holdings
from fundshadow.cash import CashAccount, account_prices, exposures, transfer_executions
from fundshadow.futures import Future, prepare_futures
from fundshadow.portfolio import build_strategy

DATES = pd.bdate_range('2022-03-01', '2022-03-31')
# Euro Stoxx 50 future: 10 EUR per point, initial margin of 5,000 EUR per contract, expiry on Friday 18 March
FUTURE = Future('FESX', 'EUR', 10.0, initial_margin=5000.0, expiry=pd.Timestamp('2022-03-18'))
QUOTES = pd.DataFrame({'FESX': 4000.0 + 10.0 * np.arange(len(DATES))}, index=DATES)  # +10 points a day
PRIME = CashAccount('MARGIN_PB', 'EUR', 'PRIME', kind='margin')
EXECUTING = CashAccount('MARGIN_EB', 'EUR', 'EXECUTING', kind='margin')


def execution(date, quantity, price, broker='EXECUTING'):
    return pd.DataFrame({'timestamp': [pd.Timestamp(date)], 'asset': 'FESX', 'quantity': float(quantity),
                         'price': price, 'broker': broker})


def run(executions, give_up=None, future=FUTURE, quotes=QUOTES, fx=None, accounts=(PRIME, EXECUTING)):
    accounts = list(accounts)
    executions, prices, transfers = prepare_futures([future], executions, quotes, DATES, accounts, give_up)
    prices = prices.join(account_prices(accounts, DATES))
    currencies = {future.asset: future.currency, **{account.name: account.currency for account in accounts}}
    executions = pd.concat([executions, transfer_executions(accounts, transfers, prices)], ignore_index=True)
    fx = pd.DataFrame({'EUR': 1.0}, index=DATES) if fx is None else fx
    return build_strategy(executions, prices, fx, currencies, 'EUR', DATES), transfers


def test_long_future_to_expiry_with_give_up():
    """10 contracts bought on 1 March at 3,995 through the executing broker, given up to the prime broker, held to
    the expiry of 18 March (close 4,130): the PnL is 10 x 10 x 135 points, of which 5 points of execution."""
    built, transfers = run(execution('2022-03-01', 10, 3995.0), give_up={'EXECUTING': 'PRIME'})
    total = decompose(built.trades, built.closes, built.ratios).total
    assert total['pnl_total'] == pytest.approx(10 * 10 * 135.0)
    assert total['pnl_execution'] == pytest.approx(10 * 10 * 5.0)
    held = holdings(built.trades, built.closes, built.ratios)
    # during the life of the contract, the prime broker holds the initial margin and the PnL paid, up to the
    # previous close (4,040): the 10 points of the day are called at the close and paid the next morning
    day = pd.Timestamp('2022-03-08')  # close 4,050
    assert held.at[day, 'MARGIN_PB'] == pytest.approx(10 * 5000.0 + 10 * 10 * 45.0)
    exposure = exposures(built, [PRIME, EXECUTING], pending=transfers)
    assert exposure.at[day, ('pending', 'PRIME')] == pytest.approx(10 * 10 * 10.0)
    assert exposure.at[day, ('at_risk', 'PRIME')] == pytest.approx(10 * 5000.0 + 10 * 10 * 55.0)
    assert held.at[day, 'FESX'] == pytest.approx(10.0)
    # after the expiry, the position is closed and the margin account holds the PnL, the initial margin returned
    assert held['FESX'].iloc[-1] == pytest.approx(0.0, abs=1e-9)
    assert held['MARGIN_PB'].iloc[-1] == pytest.approx(10 * 10 * 135.0)
    assert set(transfers['destination']) | set(transfers['source']) == {'EUR', 'MARGIN_PB'}
    assert transfers.loc[transfers['margin'] == 'initial', 'amount'].tolist() == [50000.0, 50000.0]


def test_without_give_up_the_executing_broker_holds_the_margins():
    built, transfers = run(execution('2022-03-01', -4, 4000.0))
    exposure = exposures(built, [PRIME, EXECUTING], pending=transfers)
    day = pd.Timestamp('2022-03-08')  # short 4 contracts at 4,000, close 4,050: lost 50 points, 40 paid
    # the losses are called and paid by the fund from its own cash: the account keeps the initial margin
    assert exposure.at[day, ('balance', 'MARGIN_EB')] == pytest.approx(4 * 5000.0)
    # the 10 points lost on the day are owed to the broker, netted against the margin it holds
    assert exposure.at[day, ('pending', 'EXECUTING')] == pytest.approx(-4 * 10 * 10.0)
    assert exposure.at[day, ('at_risk', 'EXECUTING')] == pytest.approx(4 * 5000.0 - 4 * 10 * 10.0)
    total = decompose(built.trades, built.closes, built.ratios).total['pnl_total']
    assert total == pytest.approx(-4 * 10 * (4130.0 - 4000.0))
    assert exposure.at[day, ('at_risk', 'PRIME')] == pytest.approx(0.0)
    with pytest.raises(ValueError, match='No margin account of EXECUTING'):
        run(execution('2022-03-01', 1, 4000.0), accounts=[PRIME])


def test_payment_lag():
    trade = execution('2022-03-17', 1, 4120.0)
    holidays = [pd.Timestamp('2022-03-21')]  # an imaginary holiday of the clearing house on Monday
    same_day = prepare_futures([FUTURE], trade, QUOTES, DATES, [EXECUTING], payment_lag=0)[2]
    lagged = prepare_futures([FUTURE], trade, QUOTES, DATES, [EXECUTING], holidays=holidays)[2]
    assert same_day['timestamp'].tolist() == same_day['due'].tolist()
    # the initial margin called on Thursday 17 is paid on Friday 18, the variation margin and the initial margin
    # returned at the expiry on Friday 18 are paid on Tuesday 22
    assert lagged['timestamp'].dt.day.tolist() == [18, 22, 22]


def test_weekly_margins_add_up_to_the_daily_ones():
    trades = pd.concat([execution('2022-03-01', 10, 3995.0), execution('2022-03-09', -4, 4075.0)])
    daily = prepare_futures([FUTURE], trades, QUOTES, DATES, [EXECUTING])[2]
    weekly = prepare_futures([FUTURE], trades, QUOTES, DATES[DATES.day_of_week == 4], [EXECUTING])[2]

    def net(transfers, kind):
        part = transfers[transfers['margin'] == kind]
        return (part['amount'] * np.where(part['destination'] == 'MARGIN_EB', 1.0, -1.0)).sum()

    assert net(daily, 'variation') == pytest.approx(net(weekly, 'variation'))
    assert net(daily, 'variation') == pytest.approx(10 * 10 * 135.0 - 4 * 10 * (4130.0 - 4075.0))
    assert net(daily, 'initial') == pytest.approx(0.0)


def test_future_in_a_foreign_currency():
    """2 S&P 500 futures (50 USD a point) held over the month, +10 points a day: the margins are paid in USD and stay
    in USD, so the PnL in EUR is the 22 x 1,000 USD earned, valued at the final rate of 0.95. The margin of the last
    day is paid after the end of the history: it is still in the position."""
    future = Future('ES', 'USD', 50.0, initial_margin=0.0)
    account = CashAccount('MARGIN_USD', 'USD', 'EXECUTING', kind='margin')
    quotes = QUOTES.rename(columns={'FESX': 'ES'})
    fx = pd.DataFrame({'EUR': 1.0, 'USD': 0.90}, index=DATES)
    fx.loc[DATES >= '2022-03-15', 'USD'] = 0.95
    trade = execution('2022-03-01', 2, 4000.0).assign(asset='ES')
    built, _ = run(trade, future=future, quotes=quotes, fx=fx, accounts=[account])
    held = holdings(built.trades, built.closes, built.ratios).iloc[-1]
    assert held['MARGIN_USD'] == pytest.approx(21 * 1000.0)
    total = decompose(built.trades, built.closes, built.ratios).total['pnl_total']
    assert total == pytest.approx(0.95 * 22 * 1000.0)


def test_losses_are_taken_from_the_excess_then_called():
    """One contract bought at 4,000, closes 4,010, 4,020, 4,000, 3,980, margins paid the same day: the gains stay in
    the account above the initial margin, a loss is taken from them first, the rest is called and paid by the fund
    from its own cash, so the account never falls below the initial margin."""
    days = DATES[:5]
    quotes = pd.DataFrame({'FESX': [4000.0, 4010.0, 4020.0, 4000.0, 3980.0]}, index=days)
    executions, prices, transfers = prepare_futures([FUTURE], execution(days[0], 1, 4000.0), quotes, days,
                                                    [EXECUTING], payment_lag=0)
    called = transfers[transfers['margin'] == 'call']
    assert called['amount'].tolist() == [200.0] and called['due'].tolist() == [days[4]]
    prices = prices.join(account_prices([EXECUTING], days))
    executions = pd.concat([executions, transfer_executions([EXECUTING], transfers, prices)], ignore_index=True)
    built = build_strategy(executions, prices, pd.DataFrame({'EUR': 1.0}, index=days),
                           {'FESX': 'EUR', 'MARGIN_EB': 'EUR'}, 'EUR', days)
    held = holdings(built.trades, built.closes, built.ratios)
    assert held['MARGIN_EB'].tolist() == pytest.approx([5000.0, 5100.0, 5200.0, 5000.0, 5000.0])
    assert decompose(built.trades, built.closes, built.ratios).total['pnl_total'] == pytest.approx(-200.0)
