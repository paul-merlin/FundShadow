"""Accounting identities of the decomposition (Propositions 1 and 2 of the paper) on random strategies."""
import numpy as np
import pandas as pd
import pytest

from fundshadow import COMPONENTS, aggregate, decompose, decompose_timeseries, holdings, holdings_at

ADDITIVE_OVER_PERIODS = ['pnl_total', 'pnl_execution', 'pnl_holding']


def random_strategy(seed=0, nb_date=60, nb_asset=5, nb_trade=200, with_ratios=True):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range('2020-01-01', periods=nb_date) + pd.Timedelta(hours=17, minutes=30)
    assets = ['A{}'.format(k) for k in range(nb_asset)]
    returns = rng.normal(0, 0.02, (nb_date, nb_asset))
    closes = pd.DataFrame(100 * np.exp(np.cumsum(returns, axis=0)), index=dates, columns=assets)
    ratios = None
    if with_ratios:
        ratios = pd.DataFrame(1.0, index=dates, columns=assets)
        ratios.iloc[20, 1] = 2.0  # two-for-one split: the close is halved, the position doubled
        closes.iloc[20:, 1] /= 2.0
    j = np.sort(rng.integers(0, nb_date, nb_trade))
    k = rng.integers(0, nb_asset, nb_trade)
    timestamps = dates[j] - pd.to_timedelta(rng.integers(0, 8 * 60, nb_trade), unit='min')
    trades = pd.DataFrame({
        'timestamp': timestamps, 'asset': np.array(assets)[k],
        'quantity': rng.normal(0, 100, nb_trade).round(),
        'price': closes.to_numpy()[j, k] * (1 + rng.normal(0, 0.005, nb_trade))})
    return trades, closes, ratios


def pnl_eq3(trades, closes, ratios):
    """PnL from inception by Eq. 3, computed naively: final value minus the net amount paid."""
    positions = holdings(trades, closes, ratios)
    return (positions.iloc[-1] * closes[positions.columns].iloc[-1]).sum() - (trades['quantity'] *
                                                                             trades['price']).sum()


@pytest.mark.parametrize('seed', range(5))
def test_identities(seed):
    trades, closes, ratios = random_strategy(seed)
    result = decompose(trades, closes, ratios)
    assert max(result.residuals.values()) < 1e-6
    assert result.total['pnl_total'] == pytest.approx(pnl_eq3(trades, closes, ratios), rel=1e-10)


@pytest.mark.parametrize('seed', range(5))
def test_additivity_over_a_partition(seed):
    trades, closes, ratios = random_strategy(seed)
    whole = decompose(trades, closes, ratios).total
    parts = sum(decompose(part, closes, ratios).total for _, part in trades.groupby(trades.index % 3))
    np.testing.assert_allclose(parts[COMPONENTS], whole[COMPONENTS], rtol=1e-9, atol=1e-6)


@pytest.mark.parametrize('seed', range(5))
def test_additivity_over_sub_periods(seed):
    trades, closes, ratios = random_strategy(seed)
    middle = closes.index[25]
    whole = decompose(trades, closes, ratios).total
    first = decompose(trades, closes, ratios, end=middle).total
    second = decompose(trades, closes, ratios, start=middle).total
    np.testing.assert_allclose((first + second)[ADDITIVE_OVER_PERIODS], whole[ADDITIVE_OVER_PERIODS],
                               rtol=1e-9, atol=1e-6)


def test_timeseries_matches_decompose():
    trades, closes, ratios = random_strategy(1)
    series = decompose_timeseries(trades, closes, ratios)
    for date in closes.index[[0, 10, 33, -1]]:
        np.testing.assert_allclose(series.loc[date, COMPONENTS].to_numpy(float),
                                   decompose(trades, closes, ratios, end=date).total[COMPONENTS].to_numpy(float),
                                   rtol=1e-9, atol=1e-6)


def test_trade_at_the_close_has_no_execution_pnl():
    trades, closes, _ = random_strategy(2, with_ratios=False)
    j = closes.index.searchsorted(trades['timestamp'])
    trades['price'] = [closes.iat[row, closes.columns.get_loc(asset)] for row, asset in zip(j, trades['asset'])]
    assert decompose(trades, closes).total['pnl_execution'] == pytest.approx(0.0, abs=1e-8)


def test_split_rescales_positions():
    trades, closes, ratios = random_strategy(3)
    before = holdings(trades[trades['timestamp'] < closes.index[19]], closes, ratios)
    assert before.iloc[-1]['A1'] == pytest.approx(2 * before.iloc[19]['A1'])


def test_aggregate_by_group():
    trades, closes, ratios = random_strategy(4)
    result = decompose(trades, closes, ratios)
    groups = aggregate(result, {'A0': 'x', 'A1': 'x', 'A2': 'y'})
    assert set(groups.index) == {'x', 'y', 'Unclassified'}
    np.testing.assert_allclose(groups.sum()[COMPONENTS], result.total[COMPONENTS], rtol=1e-12, atol=1e-8)


def test_holdings_at_valuation_dates_are_the_holdings():
    trades, closes, ratios = random_strategy(seed=3)
    at = holdings_at(trades, closes, closes.index, ratios)
    assert np.allclose(at.to_numpy(), holdings(trades, closes, ratios).to_numpy())


def test_intraday_holdings_with_a_split():
    """100 bought on day 1; a two-for-one split on day 2, before which the 100 shares become 200; 10 bought at 9:00
    and 50 sold at 15:00 on day 2, in shares after the split."""
    dates = pd.bdate_range('2023-03-06', periods=3) + pd.Timedelta(hours=17, minutes=30)
    closes = pd.DataFrame({'A': [100.0, 50.0, 51.0]}, index=dates)
    ratios = pd.DataFrame({'A': [1.0, 2.0, 1.0]}, index=dates)
    day = dates.normalize()
    trades = pd.DataFrame({'timestamp': [day[0] + pd.Timedelta(hours=10), day[1] + pd.Timedelta(hours=9),
                                         day[1] + pd.Timedelta(hours=15)],
                           'asset': 'A', 'quantity': [100.0, 10.0, -50.0], 'price': [100.0, 50.0, 50.0]})
    times = [day[0] + pd.Timedelta(hours=9), day[1] + pd.Timedelta(hours=8), day[1] + pd.Timedelta(hours=9),
             day[1] + pd.Timedelta(hours=12), dates[1]]
    assert holdings_at(trades, closes, times, ratios)['A'].tolist() == pytest.approx([0.0, 200.0, 210.0, 210.0, 160.0])
    assert holdings_at(trades, closes, dates[0], ratios)['A'].iloc[0] == pytest.approx(100.0)
    with pytest.raises(ValueError, match='after the last'):
        holdings_at(trades, closes, dates[-1] + pd.Timedelta(hours=1), ratios)
