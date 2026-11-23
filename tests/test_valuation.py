"""Valuation frequency of the fund and price lags of the assets (target funds)."""
import numpy as np
import pandas as pd
import pytest

from fundshadow import decompose, holdings, lagged_prices, valuation_dates
from fundshadow.fund import ShareClass, run_fund
from fundshadow.portfolio import build_strategy
from fundshadow.share import share_fees, share_fraction, transpose
from test_fund import DATES, executions, market

# a split and a cash dividend between two weekly valuation dates (a Wednesday and a Tuesday)
CORPORATE = pd.DataFrame({'date': [DATES[37], DATES[51]], 'asset': ['EU1', 'UK1'], 'ratio': [2.0, 1.03],
                          'obtained': [2.0, 1.0], 'cash': [1.0, 1.03]})


def test_valuation_dates():
    weekly = valuation_dates(DATES, 'W')
    assert weekly[0] == DATES[0] and weekly[-1] == DATES[-1]
    assert (weekly[1:-1].day_of_week == 4).all()
    monthly = valuation_dates(DATES, 'M')
    assert list(monthly[1:].month) == [1, 2, 3, 4] and monthly[1] == pd.Timestamp('2021-01-29')
    assert valuation_dates(DATES, 'D').equals(DATES)


def test_lagged_prices():
    prices = pd.DataFrame({'stock': np.arange(10.0), 'fund': np.arange(10.0)}, index=DATES[:10])
    prices.loc[~prices.index.isin(DATES[:10:5]), 'fund'] = np.nan  # a NAV every five days
    lagged = lagged_prices(prices, {'fund': 2}).ffill()
    assert lagged.loc[DATES[:10], 'stock'].tolist() == list(range(10))
    # the NAV of a date is known two business days later, and kept until the next one is known
    assert lagged.loc[DATES[:10], 'fund'].tolist()[2:] == [0, 0, 0, 0, 0, 5, 5, 5]


@pytest.mark.parametrize('seed', range(3))
@pytest.mark.parametrize('cash', ['local', 'account', 'fund'])
@pytest.mark.parametrize('frequency', ['W', 'M'])
def test_strategy_does_not_depend_on_the_valuation_dates(seed, cash, frequency):
    """Valued weekly or monthly, the fund holds the same positions at its valuation dates and makes the same PnL,
    corporate actions between two valuation dates included."""
    prices, fx, currencies = market(seed)
    execs = executions(seed)
    prices.loc[DATES[37]:, 'EU1'] /= 2
    dates = valuation_dates(DATES, frequency)
    daily = build_strategy(execs, prices, fx, currencies, 'EUR', DATES, CORPORATE, corporate_cash=cash)
    sparse = build_strategy(execs, prices, fx, currencies, 'EUR', dates, CORPORATE, corporate_cash=cash)
    positions = holdings(daily.trades, daily.closes, daily.ratios)
    sparse_positions = holdings(sparse.trades, sparse.closes, sparse.ratios)
    np.testing.assert_allclose(sparse_positions.to_numpy(), positions.loc[dates, sparse_positions.columns].to_numpy(),
                               rtol=1e-12, atol=1e-9)
    total = decompose(daily.trades, daily.closes, daily.ratios).total['pnl_total']
    assert decompose(sparse.trades, sparse.closes, sparse.ratios).total['pnl_total'] == pytest.approx(total, rel=1e-12)


@pytest.mark.parametrize('frequency', ['W', 'M'])
def test_share_return_is_exactly_attributed_at_any_frequency(frequency):
    prices, fx, currencies = market(1)
    prices.loc[DATES[37]:, 'EU1'] /= 2
    dates = valuation_dates(DATES, frequency)
    strategy = build_strategy(executions(1), prices, fx, currencies, 'EUR', dates, CORPORATE)
    rng = np.random.default_rng(5)
    flows = pd.DataFrame({'timestamp': np.concatenate([[DATES[0]], DATES[rng.choice(np.arange(1, 80), 8)]]),
                          'share_class': 'I', 'delta_shares': np.concatenate([[3000.0], rng.normal(0, 300, 8)])})
    history = run_fund(strategy, flows, [ShareClass('I', 'EUR', fee=0.02)], fx, 'EUR')
    states = history.share_class('I')
    assert set(history.centralisations().index) <= set(dates)
    # the fees are provisioned at each valuation date over the calendar days of the period
    days = np.diff(dates.to_numpy().astype('datetime64[D]')).astype(float)
    np.testing.assert_allclose(states['fee'].iloc[1:], states['value'].shift(1).iloc[1:]
                               * (1 - 0.98 ** (days / 365)), rtol=1e-12)
    nav = states['value'] / states['shares'] / states['fx']
    whole = transpose(strategy, share_fraction(history, 'I'))
    pnl = decompose(whole.trades, whole.closes, whole.ratios).total['pnl_total']
    assert pnl - share_fees(history, 'I').sum() == pytest.approx(nav.iloc[-1] - nav.iloc[0], rel=1e-9)


def test_lagged_target_fund_and_its_distribution():
    """A target fund valued with its NAV of the previous day: its distribution is seen one day after the ex-date."""
    prices, fx, currencies = market(2)
    execs = executions(2)
    corporate = pd.DataFrame({'date': [DATES[40]], 'asset': ['EU2'], 'ratio': [1.05], 'cash': [1.05]})
    strategy = build_strategy(execs, prices, fx, currencies, 'EUR', DATES, corporate, lags={'EU2': 1})
    assert strategy.closes.at[DATES[41], 'EU2'] == prices.at[DATES[40], 'EU2']
    assert strategy.ratios['EU2'].idxmax() == DATES[41]
    dividend = strategy.trades[strategy.trades['corporate']]
    assert set(dividend['timestamp']) == {DATES[41]}
    held = holdings(strategy.trades, strategy.closes, strategy.ratios).at[DATES[40], 'EU2']
    assert (dividend['quantity'] * dividend['price']).sum() == pytest.approx(-held * 0.05 * prices.at[DATES[40], 'EU2'])
