"""Custody view: pending trades, failed settlements, settlement exposure and settled cash, by hand."""
import numpy as np
import pandas as pd
import pytest

from fundshadow import ShareClass, run_fund
from fundshadow.custody import SETTLEMENT_CYCLES, csdr_penalties, custody_view, market_claims, settlement_dates
from fundshadow.portfolio import build_strategy

DATES = pd.bdate_range('2026-03-02', periods=10)  # Monday 2 to Friday 13 March 2026
D = DATES


def market():
    prices = pd.DataFrame({'A': np.linspace(10.0, 11.8, 10), 'US1': 100.0}, index=DATES)
    fx = pd.DataFrame({'EUR': 1.0, 'USD': 0.9}, index=DATES)
    return prices, fx


def executions():
    """A purchase of 100 A settled on time; a sale of 50 A never delivered by the broker; a purchase of 10 US1 in
    dollars, paid without delivery versus payment, whose securities never come."""
    return pd.DataFrame({
        'timestamp': [D[0], D[3], D[3]], 'asset': ['A', 'A', 'US1'], 'quantity': [100.0, -50.0, 10.0],
        'price': [10.0, 12.0, 100.0], 'market': ['EU', 'EU', 'US'], 'settlement_currency': ['EUR', 'EUR', 'USD'],
        'counterparty': ['B1', 'B2', 'B3'], 'dvp': [True, True, False],
        'settled': [D[2], pd.NaT, pd.NaT], 'delivered': [pd.NaT, pd.NaT, D[4]]})


def test_settlement_dates():
    frame = pd.DataFrame({'timestamp': pd.to_datetime(['2026-03-05', '2026-03-06', '2027-10-08', '2027-10-11']),
                          'asset': 'X', 'market': ['EU', 'US', 'EU', 'EU']})
    # T+2 in Europe until 8 October 2027 (a Friday: settled on Tuesday), T+1 from Monday 11 October; T+1 in the US
    assert settlement_dates(frame).tolist() == pd.to_datetime(['2026-03-09', '2026-03-09', '2027-10-12',
                                                               '2027-10-12']).tolist()
    holidays = {'EU': ['2026-03-09']}
    assert settlement_dates(frame.iloc[:1], holidays=holidays).iloc[0] == pd.Timestamp('2026-03-10')
    with pytest.raises(ValueError, match='No settlement cycle'):
        settlement_dates(frame.assign(market='XX'))


def view(as_of=D[9], with_history=False, flows=None):
    prices, fx = market()
    trades = executions()
    strategy = build_strategy(trades, prices, fx, {'US1': 'USD'}, 'EUR', DATES)
    history = None
    if with_history:
        flows = flows if flows is not None else pd.DataFrame({'timestamp': [D[0]], 'share_class': 'A',
                                                              'delta_shares': [1000.0]})
        history = run_fund(strategy, flows, [ShareClass('A', 'EUR')], fx, 'EUR')
    return strategy, custody_view(trades, strategy, 'EUR', as_of=as_of, history=history, flow_cycle=2)


def test_pending_trades_and_fails():
    _, custody = view()
    pending = custody.pending.set_index(['date', 'execution'])
    # the purchase of A: pending until its settlement on Wednesday, exposed to the rise of A over its price of 10
    assert pending.at[(D[1], 0), 'securities'] == 100.0 and pending.at[(D[1], 0), 'cash'] == -1000.0
    assert pending.at[(D[1], 0), 'exposure'] == pytest.approx(100.0 * (10.2 - 10.0))
    assert (D[2], 0) not in pending.index
    # the sale of A on Thursday 5 March, expected on Monday 9 (T+2), never delivered: late by one business day on
    # Tuesday 10, by four on Friday 13
    assert pending.at[(D[5], 1), 'late'] == 0 and pending.at[(D[6], 1), 'late'] == 1
    assert pending.at[(D[9], 1), 'late'] == 4
    # sold at 12, A at 11.8 at the end: the fund would lose 50 x 0.2 if it had to sell again
    assert pending.at[(D[9], 1), 'exposure'] == pytest.approx(50.0 * (12.0 - 11.8))
    # the dollar purchase, paid on Friday without delivery versus payment: the whole value is at risk
    assert pending.at[(D[3], 2), 'exposure'] == pytest.approx(0.0)  # not paid yet, the price unchanged
    assert pending.at[(D[4], 2), 'exposure'] == pytest.approx(10 * 100.0 * 0.9)
    assert pending.at[(D[4], 2), 'cash'] == 0.0 and pending.at[(D[4], 2), 'securities'] == 10.0
    assert set(custody.fails['execution']) == {1, 2}
    assert custody.exposures.at[D[9], 'B3'] == pytest.approx(900.0)


def test_settled_securities_and_ladder():
    _, custody = view()
    # the sale of 50 A is in the books from Thursday 5, but the 100 A stay at the custodian
    assert custody.securities.at[D[3], 'A'] == pytest.approx(100.0)
    assert custody.securities.at[D[9], 'US1'] == pytest.approx(0.0)
    ladder = custody.ladder(D[3])
    assert ladder.at[pd.Timestamp('2026-03-09'), 'EUR'] == pytest.approx(600.0)
    assert ladder.at[pd.Timestamp('2026-03-06'), 'USD'] == pytest.approx(-1000.0)


def test_projection_without_custody_statements():
    trades = executions().drop(columns=['settled', 'delivered'])
    prices, fx = market()
    strategy = build_strategy(trades, prices, fx, {'US1': 'USD'}, 'EUR', DATES)
    projected = custody_view(trades, strategy, 'EUR')
    assert projected.fails.empty
    assert set(projected.pending.loc[projected.pending['date'] == D[9], 'execution']) == set()


def test_settled_cash():
    flows = pd.DataFrame({'timestamp': [D[0], D[5]], 'share_class': 'A', 'delta_shares': [1000.0, 10.0]})
    strategy, custody = view(with_history=True, flows=flows)
    cash = custody.cash
    # 100,000 subscribed; the purchase of A is paid on Wednesday 4 March
    assert cash.at[D[1], 'EUR'] == pytest.approx(100000.0)
    assert cash.at[D[2], 'EUR'] == pytest.approx(99000.0)
    # the dollars are paid on Friday 6, the sale of A is never paid, the subscription of Monday 9 is settled two
    # business days later
    assert cash.at[D[3], 'USD'] == pytest.approx(0.0) and cash.at[D[4], 'USD'] == pytest.approx(-1000.0)
    assert cash.at[D[5], 'EUR'] == pytest.approx(99000.0) and cash.at[D[6], 'EUR'] == pytest.approx(99000.0)
    subscribed = run_fund(strategy, flows, [ShareClass('A', 'EUR')], market()[1], 'EUR').fund.at[D[5], 'flow']
    assert subscribed > 0
    assert cash.at[D[7], 'EUR'] == pytest.approx(99000.0 + subscribed)


def test_target_fund_cycles():
    """A target fund subscribed at T+2 and redeemed at T+4, a holiday of its own, beside an equity at T+2."""
    frame = pd.DataFrame({'timestamp': [D[0], D[1], D[0]], 'asset': ['F', 'F', 'A'], 'quantity': [10.0, -5.0, 1.0],
                          'market': [None, None, 'EU']})
    cycles = {**SETTLEMENT_CYCLES, 'F': {'buy': 2, 'sell': 4}}
    assert settlement_dates(frame, cycles=cycles).tolist() == [D[2], D[5], D[2]]
    assert settlement_dates(frame, cycles=cycles, holidays={'F': [D[2]]}).tolist() == [D[3], D[6], D[2]]
    with pytest.raises(ValueError, match='No settlement cycle'):
        settlement_dates(frame)


def dividend(payment=None):
    """A dividend of 1 per share of A, ex on Friday 6 March (A at 10.8 after it), paid on Wednesday 11."""
    frame = pd.DataFrame({'date': [D[4]], 'asset': ['A'], 'ratio': [1 + 1 / 10.8], 'cash': [1 + 1 / 10.8]})
    return frame if payment is None else frame.assign(payment_date=[payment])


def test_dividend_receivable():
    prices, fx = market()
    trades = executions()
    flows = pd.DataFrame({'timestamp': [D[0]], 'share_class': 'A', 'delta_shares': [1000.0]})
    views, navs = [], []
    for corporate in (dividend(), dividend(D[7])):
        strategy = build_strategy(trades, prices, fx, {'US1': 'USD'}, 'EUR', DATES, corporate=corporate)
        history = run_fund(strategy, flows, [ShareClass('A', 'EUR')], fx, 'EUR')
        views.append(custody_view(trades, strategy, 'EUR', as_of=D[9], history=history))
        navs.append(history.fund['aum'])
    pd.testing.assert_series_equal(navs[0], navs[1])  # a receivable is in the NAV
    # 50 shares of A entitled: the sale of 50 on Thursday 5, before the ex-date, gives the dividend to the buyer even
    # if it is not settled (a market claim)
    payments = build_strategy(trades, prices, fx, {'US1': 'USD'}, 'EUR', DATES, corporate=dividend(D[7])).payments
    assert payments[['asset', 'currency']].iloc[0].tolist() == ['A', 'EUR']
    assert payments['cash'].iloc[0] == pytest.approx(50.0)
    receivables = views[1].receivables
    assert receivables['date'].tolist() == [D[4], D[5], D[6]]
    gap = views[0].cash['EUR'] - views[1].cash['EUR']
    assert gap.to_numpy() == pytest.approx([0, 0, 0, 0, 50, 50, 50, 0, 0, 0])
    assert views[1].ladder(D[4]).at[D[7], 'EUR'] == pytest.approx(50.0)
    assert views[0].receivables.empty


def test_foreign_dividend_converted_at_payment():
    """A dollar share bought in euros: no dollar account, the custodian converts the dividend of 2 dollars a share
    into euros, at the payment date. Until then the fund holds the dollars, a receivable exposed to the dollar."""
    prices = pd.DataFrame({'U': 100.0}, index=DATES)
    fx = pd.DataFrame({'EUR': 1.0, 'USD': np.linspace(0.90, 0.99, 10)}, index=DATES)
    trades = pd.DataFrame({'timestamp': [D[0]], 'asset': ['U'], 'quantity': [10.0], 'price': [100.0],
                           'settlement_currency': ['EUR'], 'fx': [0.9]})
    event = pd.DataFrame({'date': [D[2]], 'asset': ['U'], 'ratio': [1.02], 'cash': [1.02]})
    flows = pd.DataFrame({'timestamp': [D[0]], 'share_class': 'A', 'delta_shares': [1000.0]})
    aum = {}
    for payment in (None, D[5]):
        corporate = event if payment is None else event.assign(payment_date=[payment])
        strategy = build_strategy(trades, prices, fx, {'U': 'USD'}, 'EUR', DATES, corporate=corporate)
        aum[payment] = run_fund(strategy, flows, [ShareClass('A', 'EUR')], fx, 'EUR').fund['aum']
    conversion = strategy.trades[strategy.trades['asset'] == 'USD']
    assert conversion['quantity'].tolist() == pytest.approx([20.0, -20.0])
    assert conversion['timestamp'].tolist() == [D[2], D[5]]
    difference = aum[D[5]] - aum[None]
    assert difference.iloc[:3].to_numpy() == pytest.approx(0.0)
    assert difference.iloc[-1] == pytest.approx(20.0 * (0.95 - 0.92))
    custody = custody_view(trades, strategy, 'EUR', markets={'U': 'US'},
                           history=run_fund(strategy, flows, [ShareClass('A', 'EUR')], fx, 'EUR'))
    assert custody.cash.at[D[3], 'USD'] == pytest.approx(0.0)  # not paid yet
    assert custody.receivables.loc[custody.receivables['date'] == D[3], 'cash'].iloc[0] == pytest.approx(20.0)


def test_flow_cycles():
    """Subscriptions settled at T+1, redemptions at T+3: a redemption on Monday 9 March is paid on Thursday 12."""
    flows = pd.DataFrame({'timestamp': [D[0], D[5]], 'share_class': 'A', 'delta_shares': [1000.0, -10.0]})
    prices, fx = market()
    trades = executions()
    strategy = build_strategy(trades, prices, fx, {'US1': 'USD'}, 'EUR', DATES)
    history = run_fund(strategy, flows, [ShareClass('A', 'EUR')], fx, 'EUR')
    same = custody_view(trades, strategy, 'EUR', as_of=D[9], history=history)
    split = custody_view(trades, strategy, 'EUR', as_of=D[9], history=history,
                         flow_cycle={'subscription': 1, 'redemption': 3})
    redeemed = history.fund.at[D[5], 'flow']
    assert redeemed < 0
    gap = split.cash['EUR'] - same.cash['EUR']
    assert gap.to_numpy() == pytest.approx([0, 0, 0, 0, 0, -redeemed, -redeemed, -redeemed, 0, 0])


def test_csdr_penalties():
    """The sale of 50 A at 12 on Thursday 5, expected on Monday 9, fails four business days to Friday 13. Failed by
    the buyer, a lack of cash: 600 x 2.65% / 365 a day to the fund. Failed by the fund, a lack of securities: 1 bp of
    50 A at the price of each day, 11.2 to 11.8, paid by the fund. The dollar purchase settles outside the EEA."""
    strategy, custody = view()
    trades = executions()
    penalties = csdr_penalties(custody, trades, strategy, cash_rates={'EUR': 0.0265})
    assert set(penalties['execution']) == {1}
    assert penalties['lack'].unique().tolist() == ['cash']
    assert penalties['days'].sum() == 4
    assert penalties['amount'].sum() == pytest.approx(4 * 600.0 * 0.0265 / 365.0)
    fund_fails = csdr_penalties(custody, trades.assign(failed_by=[None, 'fund', None]), strategy)
    assert fund_fails['lack'].unique().tolist() == ['securities']
    assert fund_fails['amount'].sum() == pytest.approx(-1e-4 * 50 * (11.2 + 11.4 + 11.6 + 11.8))
    assert csdr_penalties(custody, trades, strategy, categories={'A': 'illiquid_share'},
                          cash_rates={'EUR': -0.01})['amount'].sum() == 0.0  # the cash rate floored at 0


def test_market_claims():
    """A dividend of 1 on A, ex on Friday 6, record on Monday 9: the purchase of Monday 2, settled on Wednesday 4,
    brings no claim; the sale of Thursday 5, never delivered, leaves the fund the dividend of 50 shares it owes the
    buyer."""
    strategy, _ = view()
    claims = market_claims(executions(), dividend(D[7]), strategy)
    assert claims['execution'].tolist() == [1]
    assert claims.at[0, 'record_date'] == D[5] and claims.at[0, 'counterparty'] == 'B2'
    assert claims.at[0, 'amount'] == pytest.approx(-50.0)
    assert claims.at[0, 'payment_date'] == D[7]
    # had the purchase settled after the record date, the seller would owe the fund its dividend
    late = executions().assign(settled=[D[6], pd.NaT, pd.NaT])
    assert market_claims(late, dividend(), strategy).set_index('execution').at[0, 'amount'] == pytest.approx(100.0)
