"""Dealing terms of target funds: NAV dates, cut-off, notice, settlement and gates, by hand (calendar of 2026)."""
import pandas as pd
import pytest

from fundshadow.custody import SETTLEMENT_CYCLES, settlement_dates
from fundshadow.target_funds import (FundTerms, lots, nav_dates, order_dates, redemption_ladder, redemption_schedule,
                                     settlement_cycles)

T = pd.Timestamp


def test_daily_fund_cutoff():
    """Daily NAV, orders until noon of the NAV date, subscriptions paid at T+2, redemptions at T+3."""
    daily = FundTerms()
    assert order_dates(daily, T('2026-03-02 10:00'), 'sell') == (T('2026-03-02'), T('2026-03-05'))
    assert order_dates(daily, T('2026-03-02 14:00'), 'sell') == (T('2026-03-03'), T('2026-03-06'))
    assert order_dates(daily, T('2026-03-02 14:00'), 'buy') == (T('2026-03-03'), T('2026-03-05'))
    # cut-off at noon the business day before the NAV date: Friday noon for Monday
    early = FundTerms(cutoff_days=1)
    assert order_dates(early, T('2026-03-02 10:00'), 'sell')[0] == T('2026-03-03')
    assert order_dates(early, T('2026-03-06 11:00'), 'sell')[0] == T('2026-03-09')
    assert order_dates(early, T('2026-03-06 13:00'), 'sell')[0] == T('2026-03-10')


def test_monthly_fund_notice_and_holidays():
    """Monthly NAV on the last business day, 30 calendar days of notice for a redemption, paid at T+5."""
    monthly = FundTerms(frequency='BME', redemption_notice=pd.Timedelta(days=30), redemption_settlement=5)
    # the deadline of 31 March is 1 March at noon: an order of 2 March is dealt at the end of April
    assert order_dates(monthly, T('2026-03-02'), 'sell') == (T('2026-04-30'), T('2026-05-07'))
    assert order_dates(monthly, T('2026-03-02'), 'buy')[0] == T('2026-03-31')  # no notice to subscribe
    holiday = FundTerms(frequency='BME', redemption_notice=pd.Timedelta(days=30), holidays=('2026-04-30',))
    assert order_dates(holiday, T('2026-03-02'), 'sell')[0] == T('2026-04-29')
    explicit = FundTerms(frequency=['2026-03-13', '2026-06-12'])
    assert nav_dates(explicit, '2026-03-01', '2026-12-31').tolist() == [T('2026-03-13'), T('2026-06-12')]
    assert order_dates(explicit, T('2026-03-14'), 'sell')[0] == T('2026-06-12')


def test_fund_level_gate():
    """A quarterly fund of 1,000 shares gated at 10% per NAV date; the fund redeems 300 shares."""
    gated = FundTerms(frequency='BQE', gate=0.1)
    alone = redemption_schedule(gated, 300.0, T('2026-03-02'), fund_shares=1000.0)
    assert alone['redeemed'].tolist() == pytest.approx([100.0, 100.0, 100.0])
    assert alone['nav_date'].tolist() == [T('2026-03-31'), T('2026-06-30'), T('2026-09-30')]
    # a run: the other investors ask 20% of the fund at every NAV date, the gate is shared pro rata
    run = redemption_schedule(gated, 300.0, T('2026-03-02'), fund_shares=1000.0, others=0.2)
    assert run['redeemed'].iloc[0] == pytest.approx(300.0 * 100.0 / 500.0)
    assert run['redeemed'].iloc[1] == pytest.approx(240.0 * 100.0 / 440.0)
    assert run['redeemed'].sum() == pytest.approx(300.0)
    with pytest.raises(ValueError, match='fund_shares'):
        redemption_schedule(gated, 300.0, T('2026-03-02'))


def test_investor_level_gate_carried_or_sent_again():
    """25% of the holding per NAV date; the rest carried, or cancelled and sent again with 30 days of notice."""
    quarterly = FundTerms(frequency='BQE', gate=0.25, gate_level='investor')
    schedule = redemption_schedule(quarterly, 100.0, T('2026-03-02'))
    assert schedule['redeemed'].tolist() == pytest.approx([25.0] * 4)
    assert schedule['remaining'].iloc[-1] == pytest.approx(0.0)
    carried = FundTerms(frequency='BME', redemption_notice=pd.Timedelta(days=30), gate=0.5, gate_level='investor')
    assert redemption_schedule(carried, 10.0, T('2026-03-02'))['nav_date'].tolist() == [T('2026-04-30'),
                                                                                         T('2026-05-29')]
    resent = FundTerms(frequency='BME', redemption_notice=pd.Timedelta(days=30), gate=0.5, gate_level='investor',
                       gate_carry=False)
    # sent again on 30 April after noon: too late for 29 May (deadline 29 April at noon), dealt at the end of June
    assert redemption_schedule(resent, 10.0, T('2026-03-02'))['nav_date'].tolist() == [T('2026-04-30'),
                                                                                        T('2026-06-30')]


def test_redemption_ladder_and_cycles():
    terms = {'DAILY': FundTerms(), 'GATED': FundTerms(frequency='BQE', gate=0.5, gate_level='investor',
                                                         redemption_settlement=2)}
    positions = pd.Series({'DAILY': 10.0, 'GATED': 4.0, 'EQUITY': 100.0})
    prices = pd.Series({'DAILY': 50.0, 'GATED': 100.0, 'EQUITY': 1.0})
    ladder = redemption_ladder(positions, prices, terms, T('2026-03-02 09:00'))
    assert ladder.at[T('2026-03-05'), 'DAILY'] == pytest.approx(500.0)
    assert ladder.at[T('2026-04-02'), 'GATED'] == pytest.approx(200.0)
    assert ladder.at[T('2026-07-02'), 'GATED'] == pytest.approx(200.0)
    assert ladder.to_numpy().sum() == pytest.approx(900.0)
    # the executions of a target fund, dated at their NAV date, settle at its cycles
    executions = pd.DataFrame({'timestamp': [T('2026-03-02')] * 2, 'asset': ['GATED'] * 2,
                               'quantity': [1.0, -1.0]})
    cycles = {**SETTLEMENT_CYCLES, **settlement_cycles(terms)}
    assert settlement_dates(executions, cycles=cycles).tolist() == [T('2026-03-04'), T('2026-03-04')]


def test_lock_up_hard_and_soft():
    """One year of lock-up from a subscription of 15 June 2025, monthly NAV."""
    hard = FundTerms(frequency='BME', lock_up=pd.DateOffset(years=1))
    assert order_dates(hard, T('2026-03-02'), 'sell', subscribed=T('2025-06-15'))[0] == T('2026-06-30')
    schedule = redemption_schedule(hard, 10.0, T('2026-03-02'), subscribed=T('2025-06-15'))
    assert schedule['nav_date'].tolist() == [T('2026-06-30')] and schedule['fee'].iloc[0] == 0.0
    # a soft lock-up: redeemed at once against 5%, then 1% of redemption fee
    soft = FundTerms(frequency='BME', lock_up=pd.DateOffset(years=1), lock_up_fee=0.05, redemption_fee=0.01)
    early = redemption_schedule(soft, 10.0, T('2026-03-02'), subscribed=T('2025-06-15'))
    assert early['nav_date'].iloc[0] == T('2026-03-31') and early['paid'].iloc[0] == pytest.approx(9.5)
    late = redemption_schedule(soft, 10.0, T('2026-07-01'), subscribed=T('2025-06-15'))
    assert late['fee'].iloc[0] == 0.01 and late['paid'].iloc[0] == pytest.approx(9.9)


def test_suspension():
    """NAV suspended from Tuesday 3 to Thursday 5 March: an order of Tuesday is dealt on Friday."""
    suspended = FundTerms(suspensions=(('2026-03-03', '2026-03-05'),))
    assert order_dates(suspended, T('2026-03-03 10:00'), 'sell') == (T('2026-03-06'), T('2026-03-11'))
    gated = FundTerms(gate=0.5, gate_level='investor', suspensions=(('2026-03-03', '2026-03-05'),))
    assert redemption_schedule(gated, 10.0, T('2026-03-02 10:00'))['nav_date'].tolist() == [T('2026-03-02'),
                                                                                           T('2026-03-06')]


def test_side_pocket_and_fee():
    """20% of the fund in a side pocket, 2% of redemption fee: of 100 shares at 10, 784 paid at T+3, 200 later."""
    unknown = FundTerms(side_pocket=0.2, redemption_fee=0.02)
    ladder = redemption_ladder(pd.Series({'F': 100.0}), pd.Series({'F': 10.0}), {'F': unknown},
                               T('2026-03-02 09:00'))
    assert ladder.index[0] == T('2026-03-05') and pd.isna(ladder.index[-1])
    assert ladder['F'].tolist() == pytest.approx([784.0, 200.0])
    known = FundTerms(side_pocket=0.2, side_pocket_release='2027-06-30')
    ladder = redemption_ladder(pd.Series({'F': 100.0}), pd.Series({'F': 10.0}), {'F': known},
                               T('2026-03-02 09:00'))
    assert ladder.at[T('2027-06-30'), 'F'] == pytest.approx(200.0)
    with pytest.raises(ValueError, match='side_pocket'):
        FundTerms(side_pocket=1.5)


def register():
    """Subscriptions of 60 shares on 10 January 2025 and 40 on 10 September 2025, a redemption of 20 on 1 December."""
    return pd.DataFrame({'timestamp': [T('2025-01-10'), T('2025-09-10'), T('2025-12-01')], 'asset': 'F',
                         'quantity': [60.0, 40.0, -20.0]})


def test_lots():
    fifo = lots(register(), 'F', T('2026-03-02'))
    assert fifo['subscribed'].tolist() == [T('2025-01-10'), T('2025-09-10')]
    assert fifo['quantity'].tolist() == [40.0, 40.0]
    assert lots(register(), 'F', T('2026-03-02'), order='lifo')['quantity'].tolist() == [60.0, 20.0]
    assert lots(register(), 'F', T('2025-10-01'))['quantity'].tolist() == [60.0, 40.0]
    # from an inventory of 31 December 2025: the lots of the register, then the executions after it
    opening = pd.DataFrame({'subscribed': [T('2024-05-01')], 'quantity': [100.0]})
    after = pd.DataFrame({'timestamp': [T('2025-12-31'), T('2026-02-02')], 'asset': 'F', 'quantity': [100.0, -30.0]})
    restarted = lots(after, 'F', opening=opening, since=T('2025-12-31'))
    assert restarted.values.tolist() == [[T('2024-05-01'), 70.0]]
    with pytest.raises(ValueError, match='More shares'):
        lots(register().assign(quantity=[60.0, 40.0, -120.0]), 'F')


def test_lock_up_by_lot():
    """One year of lock-up, monthly NAV, 80 shares redeemed on 2 March 2026: the lot of January 2025 is free, the
    lot of September 2025 locked up until 10 September 2026."""
    held = lots(register(), 'F', T('2026-03-02'))
    hard = FundTerms(frequency='BME', lock_up=pd.DateOffset(years=1))
    schedule = redemption_schedule(hard, 80.0, T('2026-03-02'), subscribed=held)
    assert schedule[['nav_date', 'subscribed', 'redeemed']].values.tolist() == [
        [T('2026-03-31'), T('2025-01-10'), 40.0], [T('2026-09-30'), T('2025-09-10'), 40.0]]
    soft = FundTerms(frequency='BME', lock_up=pd.DateOffset(years=1), lock_up_fee=0.05)
    schedule = redemption_schedule(soft, 80.0, T('2026-03-02'), subscribed=held)
    assert schedule['nav_date'].tolist() == [T('2026-03-31')] * 2
    assert schedule['paid'].tolist() == pytest.approx([40.0, 38.0])
    # an investor-level gate of 50%: 40 shares per NAV date, the oldest lot first, or the newest
    gated = FundTerms(frequency='BME', lock_up=pd.DateOffset(years=1), lock_up_fee=0.05, gate=0.5,
                      gate_level='investor')
    schedule = redemption_schedule(gated, 80.0, T('2026-03-02'), subscribed=held)
    assert schedule[['nav_date', 'fee']].values.tolist() == [[T('2026-03-31'), 0.0], [T('2026-04-30'), 0.05]]
    newest = FundTerms(frequency='BME', lock_up=pd.DateOffset(years=1), lock_up_fee=0.05, gate=0.5,
                       gate_level='investor', lot_order='lifo')
    schedule = redemption_schedule(newest, 80.0, T('2026-03-02'), subscribed=held)
    assert schedule[['subscribed', 'fee']].values.tolist() == [[T('2025-09-10'), 0.05], [T('2025-01-10'), 0.0]]
    # an order of 50 shares takes the old lot and 10 shares of the new one
    partial = redemption_schedule(hard, 50.0, T('2026-03-02'), subscribed=held)
    assert partial['redeemed'].tolist() == [40.0, 10.0]
    with pytest.raises(ValueError, match='fewer shares'):
        redemption_schedule(hard, 90.0, T('2026-03-02'), subscribed=held)
    # through the ladder, lots by asset
    ladder = redemption_ladder(pd.Series({'F': 80.0}), pd.Series({'F': 10.0}), {'F': hard}, T('2026-03-02'),
                               subscribed={'F': held})
    assert ladder['F'].tolist() == pytest.approx([400.0, 400.0])
