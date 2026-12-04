"""Asset side, liability side and share-portfolio on synthetic funds."""
import numpy as np
import pandas as pd
import pytest

from fundshadow import decompose, holdings
from fundshadow.fund import ShareClass, run_fund
from fundshadow.portfolio import build_strategy, corporate_trades
from fundshadow.share import share_fees, share_fraction, transpose

DATES = pd.bdate_range('2021-01-04', periods=80)


def market(seed=0):
    rng = np.random.default_rng(seed)
    prices = pd.DataFrame(50 * np.exp(np.cumsum(rng.normal(0, 0.015, (len(DATES), 4)), axis=0)), index=DATES,
                          columns=['EU1', 'EU2', 'UK1', 'CH1'])
    fx = pd.DataFrame({'EUR': 1.0, 'GBP': 1.15 * np.exp(np.cumsum(rng.normal(0, 0.004, len(DATES)))),
                       'CHF': 0.92 * np.exp(np.cumsum(rng.normal(0, 0.003, len(DATES)))),
                       'USD': 0.85 * np.exp(np.cumsum(rng.normal(0, 0.005, len(DATES))))}, index=DATES)
    currencies = {'EU1': 'EUR', 'EU2': 'EUR', 'UK1': 'GBP', 'CH1': 'CHF'}
    return prices, fx, currencies


def executions(seed=0, nb=120):
    prices, fx, currencies = market(seed)
    rng = np.random.default_rng(seed + 1)
    j = np.sort(rng.integers(0, len(DATES), nb))
    j[:4] = 0
    assets = rng.choice(prices.columns, nb)
    assets[:4] = prices.columns
    quantity = rng.normal(0, 200, nb).round()
    quantity[:4] = 1000
    price = prices.to_numpy()[j, [prices.columns.get_loc(a) for a in assets]] * (1 + rng.normal(0, 0.003, nb))
    settlement = [currencies[a] if rng.random() < 0.7 else 'EUR' for a in assets]
    rate = [1.0 if s == currencies[a] else fx.iat[k, fx.columns.get_loc(currencies[a])] * (1 + rng.normal(0, 1e-3))
            for s, a, k in zip(settlement, assets, j)]
    return pd.DataFrame({'timestamp': DATES[j], 'asset': assets, 'quantity': quantity, 'price': price,
                         'costs': np.abs(quantity * price) * 1e-3, 'settlement_currency': settlement, 'fx': rate})


def fund(seed=0, flows_at_official=False, two_classes=False):
    prices, fx, currencies = market(seed)
    strategy = build_strategy(executions(seed), prices, fx, currencies, 'EUR', DATES)
    rng = np.random.default_rng(seed + 2)
    flow_dates = DATES[np.sort(rng.choice(np.arange(1, len(DATES)), 12, replace=False))]
    flows = pd.DataFrame({'timestamp': np.concatenate([[DATES[0]], flow_dates]), 'share_class': 'I',
                          'delta_shares': np.concatenate([[3000.0], rng.normal(0, 300, 12).round()])})
    classes = [ShareClass('I', 'EUR', fee=0.007)]
    if two_classes:
        classes.append(ShareClass('R', 'USD', fee=0.015, initial_price=1000.0))
        flows = pd.concat([flows, pd.DataFrame({'timestamp': [DATES[10], DATES[40]], 'share_class': 'R',
                                                'delta_shares': [100.0, -30.0]})], ignore_index=True)
    if flows_at_official:
        flows['nav'] = 100.0 * (1 + rng.normal(0, 0.05, len(flows)))
    return strategy, run_fund(strategy, flows, classes, fx, 'EUR'), fx


def test_cash_dividend_is_a_sale_at_the_close():
    event = pd.Series({'asset': 'X', 'ratio': 1.02, 'obtained': 1.0, 'cash': 1.02, 'spinoff_asset': None,
                       'spinoff_obtained': 0.0})
    [(asset, quantity, price)] = corporate_trades(1000.0, event, 50.0, 0.0)
    assert (asset, quantity, price) == ('X', pytest.approx(-20.0), pytest.approx(50.0))


def test_spinoff_is_cash_neutral_without_cash():
    event = pd.Series({'asset': 'X', 'ratio': 1.25, 'obtained': 1.0, 'cash': 1.0, 'spinoff_asset': 'Y',
                       'spinoff_obtained': 0.5})
    trades = corporate_trades(1000.0, event, 40.0, 20.0)
    assert sum(q * p for _, q, p in trades) == pytest.approx(0.0)
    assert trades[1][:2] == ('Y', 500.0)


def test_corporate_actions_rescale_and_pay():
    prices, fx, currencies = market(3)
    execs = executions(3)
    corporate = pd.DataFrame({'date': [DATES[30], DATES[50]], 'asset': ['UK1', 'EU1'], 'shares': [1.0, 2.0],
                              'dividend': [0.03 * prices.at[DATES[30], 'UK1'], 0.0]})
    prices.loc[DATES[50]:, 'EU1'] /= 2
    strategy = build_strategy(execs, prices, fx, currencies, 'EUR', DATES, corporate, corporate_cash='local')
    plain = build_strategy(execs, prices, fx, currencies, 'EUR', DATES)
    with_ca, without = holdings(strategy.trades, strategy.closes, strategy.ratios), holdings(plain.trades, plain.closes)
    # the split doubles the position carried from the previous close, then the trades of the day are added
    traded_that_day = without.at[DATES[50], 'EU1'] - without.at[DATES[49], 'EU1']
    assert with_ca.at[DATES[50], 'EU1'] == pytest.approx(2 * without.at[DATES[49], 'EU1'] + traded_that_day)
    dividend = strategy.trades[strategy.trades['corporate'] & strategy.trades['fx_leg']]
    assert set(dividend['asset']) == {'GBP'}
    received = dividend['quantity'].sum()
    assert received == pytest.approx(without.at[DATES[29], 'UK1'] * 0.03 * prices.at[DATES[30], 'UK1'])


def test_corporate_ratio_is_derived_from_what_the_holder_receives():
    """The ratio follows from the amounts per share held: a dividend net of the tax withheld, a spin-off valued at
    the close of the new shares. Without cash, a spin-off is cash-neutral."""
    prices, fx, currencies = market(3)
    execs = executions(3)
    p_eu1, p_eu2 = prices.at[DATES[30], 'EU1'], prices.at[DATES[30], 'EU2']
    corporate = pd.DataFrame({'date': [DATES[30], DATES[40]], 'asset': ['EU1', 'EU2'], 'dividend': [0.0, 2.0],
                              'withheld': [0.0, 0.5], 'spinoff_asset': ['EU2', None], 'spinoff_shares': [0.5, 0.0]})
    strategy = build_strategy(execs, prices, fx, currencies, 'EUR', DATES, corporate)
    events = strategy.corporate.set_index('source')
    assert events.at[0, 'ratio'] == pytest.approx(1 + 0.5 * p_eu2 / p_eu1)
    assert events.at[1, 'ratio'] == pytest.approx(1 + 2.0 / prices.at[DATES[40], 'EU2'])
    assert events.at[1, 'cash'] == pytest.approx(1 + 1.5 / prices.at[DATES[40], 'EU2'])
    unadjusted = build_strategy(execs, prices, fx, currencies, 'EUR', DATES)
    plain = holdings(unadjusted.trades, unadjusted.closes)
    trades = strategy.trades[strategy.trades['corporate']]
    spinoff = trades[trades['timestamp'] == DATES[30]]
    assert (spinoff['quantity'] * spinoff['price']).sum() == pytest.approx(0.0, abs=1e-9)
    dividend = trades[trades['timestamp'] == DATES[40]]  # a sale at the close, in euros
    paid = -(dividend['quantity'] * dividend['price']).sum()
    assert paid == pytest.approx(1.5 * (plain.at[DATES[39], 'EU2'] + 0.5 * plain.at[DATES[29], 'EU1']))


def test_ratio_leaving_out_the_cash_is_refused():
    prices, fx, currencies = market(3)
    corporate = pd.DataFrame({'date': [DATES[30]], 'asset': ['EU1'], 'dividend': [1.0], 'ratio': [1.0]})
    with pytest.raises(ValueError, match='leaves out the cash'):
        build_strategy(executions(3), prices, fx, currencies, 'EUR', DATES, corporate)
    with pytest.raises(ValueError, match='no longer used'):
        build_strategy(executions(3), prices, fx, currencies, 'EUR', DATES, corporate.assign(cash=1.02))


@pytest.mark.parametrize('seed', range(3))
def test_balance_sheet(seed):
    strategy, history, _ = fund(seed, two_classes=True)
    values = history.classes['value'].groupby(level='date').sum()
    np.testing.assert_allclose(values.to_numpy(), history.fund['aum'].to_numpy(), rtol=1e-12)
    ownership = history.classes['ownership'].groupby(level='date').sum()
    np.testing.assert_allclose(ownership.to_numpy(), 1.0, rtol=1e-12)


@pytest.mark.parametrize('seed', range(3))
@pytest.mark.parametrize('two_classes', [False, True])
def test_share_return_is_exactly_attributed(seed, two_classes):
    """Proposition 3: with orders executed at the rebuilt NAV, the change of NAV of a share is the PnL of the
    share-portfolio minus the fees charged to the share, for any partition of the strategy."""
    strategy, history, _ = fund(seed, two_classes=two_classes)
    states = history.share_class('I')
    fraction = share_fraction(history, 'I')
    nav_fund_ccy = states['value'] / states['shares'] / states['fx']
    change = nav_fund_ccy.iloc[-1] - nav_fund_ccy.iloc[0]
    fees = share_fees(history, 'I').sum()
    whole = transpose(strategy, fraction)
    pnl = decompose(whole.trades, whole.closes, whole.ratios).total['pnl_total']
    # the PnL of the launch date is booked in the first period: it is already in the PnL of the share-portfolio
    assert pnl - fees == pytest.approx(change, rel=1e-9, abs=1e-9)

    parts = strategy.trades['asset'].isin(['EU1', 'GBP'])
    total = 0.0
    for mask in (parts, ~parts):
        sub = transpose(strategy.subset(mask), fraction)
        total += decompose(sub.trades, sub.closes, sub.ratios).total['pnl_total']
    assert total == pytest.approx(pnl, rel=1e-9)


def test_orders_at_official_nav_create_the_given_shares():
    strategy, history, _ = fund(1, flows_at_official=True)
    states = history.share_class('I')
    assert states['shares'].iloc[-1] == pytest.approx(states['delta_shares'].sum())
    assert (states['price'].dropna() != states['nav'].dropna().reindex(states['price'].dropna().index)).any()


@pytest.mark.parametrize('seed', range(3))
def test_flow_split_is_a_partition(seed):
    from fundshadow import split_flows
    strategy, history, _ = fund(seed)
    split = split_flows(strategy, history.centralisations(), window=pd.Timedelta(hours=5))
    assert len(split.window) > 0
    whole = decompose(strategy.trades, strategy.closes, strategy.ratios).total
    flows = decompose(split.flow_driven.trades, strategy.closes, strategy.ratios).total
    conviction = decompose(split.conviction.trades, strategy.closes, strategy.ratios).total
    np.testing.assert_allclose((flows + conviction).to_numpy(float), whole.to_numpy(float), rtol=1e-9, atol=1e-6)
    # the flow-driven strategy is empty at every close and its loss is the dilution, a pure execution PnL (Eq. 13)
    assert -flows['pnl_total'] == pytest.approx(split.dilution().sum(), rel=1e-9, abs=1e-9)
    assert -split.window['sr_pnl'].sum() == pytest.approx(split.dilution().sum(), rel=1e-9, abs=1e-9)
    positions = holdings(split.flow_driven.trades, strategy.closes, strategy.ratios)
    assert np.abs(positions.to_numpy()).max(initial=0) < 1e-8
    assert flows['pnl_holding'] == pytest.approx(0.0, abs=1e-6)
    assert (split.window['timestamp'] > split.window['centralisation'] - pd.Timedelta(days=1)).all()


def test_flow_window_spans_the_week_of_a_weekly_fund():
    """A fund valued weekly may absorb its flows over several days: the trades of the week before the
    centralisation are in the window, those of the previous week are not, whatever the window."""
    from fundshadow import split_flows
    from fundshadow.fund import valuation_dates
    prices, fx, currencies = market(5)
    weekly = valuation_dates(DATES, 'W')
    strategy = build_strategy(executions(5, nb=200), prices, fx, currencies, 'EUR', weekly)
    flows = pd.DataFrame({'timestamp': [weekly[0], weekly[4], weekly[8]], 'share_class': 'I',
                          'delta_shares': [3000.0, 800.0, -600.0]})
    history = run_fund(strategy, flows, [ShareClass('I', 'EUR', fee=0.007)], fx, 'EUR')
    split = split_flows(strategy, history.centralisations(), window=pd.Timedelta(days=30))
    window = split.window
    assert len(window) > 0
    previous = {weekly[4]: weekly[3], weekly[8]: weekly[7]}
    assert all(previous[c] < t <= c for t, c in zip(window['timestamp'], window['centralisation']))
    assert (window['centralisation'] - window['timestamp']).max() >= pd.Timedelta(days=2)
    flows_pnl = decompose(split.flow_driven.trades, strategy.closes, strategy.ratios).total
    assert flows_pnl['pnl_holding'] == pytest.approx(0.0, abs=1e-6)
    assert -flows_pnl['pnl_total'] == pytest.approx(split.dilution().sum(), rel=1e-9, abs=1e-9)


def test_observed_charges_are_fees_of_the_share():
    """Charges given as observed amounts (fees actually paid, rebates) are charged to the share like the modelled
    fees: Proposition 3 still holds."""
    strategy, _, fx = fund(4)
    rng = np.random.default_rng(9)
    flows = pd.DataFrame({'timestamp': [DATES[0], DATES[20], DATES[50]], 'share_class': 'I',
                          'delta_shares': [3000.0, 500.0, -800.0]})
    charges = pd.DataFrame({'timestamp': DATES[1:], 'share_class': 'I', 'amount': rng.normal(20, 30, len(DATES) - 1)})
    history = run_fund(strategy, flows, [ShareClass('I', 'EUR', fee=0.007)], fx, 'EUR', charges=charges)
    states = history.share_class('I')
    assert states['charges'].sum() == pytest.approx(charges['amount'].sum())
    whole = transpose(strategy, share_fraction(history, 'I'))
    pnl = decompose(whole.trades, whole.closes, whole.ratios).total['pnl_total']
    nav = states['value'] / states['shares']
    assert pnl - share_fees(history, 'I').sum() == pytest.approx(nav.iloc[-1] - nav.iloc[0], rel=1e-9)
