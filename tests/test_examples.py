"""The examples run on freshly generated synthetic data, and their identities hold."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples'))
import make_data  # noqa: E402
import walkthrough  # noqa: E402


def test_walkthrough(tmp_path):
    results = walkthrough.main(make_data.main(tmp_path), verbose=False)
    nav = results['nav']
    assert results['investor'].total['pnl_total'] - results['fees'] == pytest.approx(nav.iloc[-1] - nav.iloc[0],
                                                                                      abs=1e-9)
    assert results['dilution'] > 0
    assert max(results['fund'].residuals.values()) < 1e-6


def test_bond_fund():
    pytest.importorskip('QuantLib')
    import bond_fund
    from fundshadow import holdings
    results = bond_fund.main(verbose=False)
    assert abs(results['gap']) < 1e-9
    assert results['dilution'] > 0
    assert 0.85 < results['ratio'].min() and results['ratio'].max() < 1.1
    strategy = results['strategy']
    # the margin account never falls below zero: losses beyond its excess are paid by the fund
    assert holdings(strategy.trades, strategy.closes, strategy.ratios)['MARGIN'].min() >= 0.0
    assert max(results['fund'].residuals.values()) < 1e-6


def test_fund_of_funds():
    import fund_of_funds
    results = fund_of_funds.main(verbose=False)
    assert abs(results['gap']) < 1e-9
    lagged, same_day = results['dilutions']['NAV of the day before'], results['dilutions']['NAV of the day']
    # with the NAV of the day before, the orders gain or lose against the valuation; without, they only cost
    assert (lagged > 0).any() and (lagged < 0).any()
    assert (same_day >= -1e-6).all() and same_day.sum() > 0
    assert max(results['fund'].residuals.values()) < 1e-6
