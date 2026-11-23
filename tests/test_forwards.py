"""FX forwards, checked against hand computations."""
import numpy as np
import pandas as pd
import pytest

from fundshadow import decompose, holdings
from fundshadow.forwards import discount_factors, leg_asset, prepare_forwards
from fundshadow.portfolio import build_strategy

DATES = pd.bdate_range('2022-01-03', '2022-04-29')
MATURITY = pd.Timestamp('2022-04-01')
RATES = {'EUR': pd.Series(-0.005, index=DATES), 'USD': pd.Series(0.01, index=DATES)}
N = 1_000_000.0  # USD


def fx(path):
    """EUR per USD: 0.88 on 3 January, then ``path`` (a constant or an array)."""
    usd = np.full(len(DATES), 0.88)
    usd[1:] = path
    return pd.DataFrame({'EUR': 1.0, 'USD': usd}, index=DATES)


def forward_rate(day=DATES[0], spot=0.88):
    df = {currency: discount_factors(RATES[currency], MATURITY, [day]).iloc[0] for currency in RATES}
    return spot * df['USD'] / df['EUR']


def deal(side, rate, currency='USD'):
    """Buy (side 'buy') or sell N USD at ``rate`` EUR per USD on 3 January, for 1 April."""
    usd, eur = (currency, N), ('EUR', N * rate)
    buy, sell = (usd, eur) if side == 'buy' else (eur, usd)
    return pd.DataFrame({'timestamp': [DATES[0]], 'buy_currency': buy[0], 'buy_amount': buy[1],
                         'sell_currency': sell[0], 'sell_amount': sell[1], 'maturity': MATURITY})


def run(deals, rates_fx, settlement='net', executions=None):
    trades, legs, currencies = prepare_forwards(deals, DATES, rates_fx, 'EUR', RATES, settlement=settlement)
    if executions is not None:
        trades = pd.concat([executions, trades], ignore_index=True)
    return build_strategy(trades, legs, rates_fx, currencies, 'EUR', DATES)


def test_discount_factor_by_hand():
    # 88 days from 3 January to 1 April at 1% ACT/360
    assert discount_factors(RATES['USD'], MATURITY, [DATES[0]]).iloc[0] == pytest.approx(1 / (1 + 0.01 * 88 / 360))


def test_forward_at_the_market_rate_pays_the_spot_rate_minus_the_forward_rate():
    """N USD bought forward at the market rate: no execution PnL, and the PnL at maturity is N (S_T - F)."""
    f = forward_rate()
    built = run(deal('buy', f), fx(0.90))
    total = decompose(built.trades, built.closes, built.ratios).total
    assert total['pnl_execution'] == pytest.approx(0.0, abs=1e-6)
    assert total['pnl_total'] == pytest.approx(N * (0.90 - f))
    held = holdings(built.trades, built.closes, built.ratios).iloc[-1]
    assert held[leg_asset('USD', MATURITY)] == pytest.approx(0.0, abs=1e-9)
    assert held[leg_asset('EUR', MATURITY)] == pytest.approx(0.0, abs=1e-9)


def test_forward_points_dealt_off_the_market_are_an_execution_cost():
    """Dealt 10 pips above the forward rate: an execution PnL of N x 0.001 discounted to the trade date."""
    f = forward_rate()
    built = run(deal('buy', f + 0.001), fx(0.90))
    total = decompose(built.trades, built.closes, built.ratios).total
    discount = discount_factors(RATES['EUR'], MATURITY, [DATES[0]]).iloc[0]
    assert total['pnl_execution'] == pytest.approx(-N * 0.001 * discount)
    assert total['pnl_total'] == pytest.approx(N * (0.90 - f - 0.001))


@pytest.mark.parametrize('path', [0.80, 0.95, np.linspace(0.85, 0.99, len(DATES) - 1)])
def test_hedged_dollars_earn_the_forward_points_whatever_the_dollar(path):
    """N USD held and sold forward: at maturity the PnL is N (F - S_0), the carry, whatever the path of the dollar."""
    f = forward_rate()
    dollars = pd.DataFrame({'timestamp': [DATES[0]], 'asset': 'USD', 'quantity': N, 'price': 0.88})
    built = run(deal('sell', f), fx(path), executions=dollars)
    pnl = decompose(built.trades, built.closes, built.ratios, end=MATURITY).total['pnl_total']
    assert pnl == pytest.approx(N * (f - 0.88))


def test_physical_settlement_delivers_the_currencies():
    built = run(deal('buy', forward_rate()), fx(0.90), settlement='physical')
    held = holdings(built.trades, built.closes, built.ratios).iloc[-1]
    assert held['USD'] == pytest.approx(N)
    assert decompose(built.trades, built.closes, built.ratios).total['pnl_total'] == pytest.approx(
        N * (0.90 - forward_rate()))


def test_hedged_share_class_earns_the_carry_and_not_the_dollar():
    """A EUR fund with a EUR class and a USD hedged class, launched on 3 January with 10,000 each in their currency,
    invested in cash. The hedged class buys forward the dollars its euros are worth: at maturity its NAV in USD is
    100 S_0 / F whatever the dollar, and the EUR class does not see the hedge."""
    from fundshadow import ShareClass, run_fund
    from fundshadow.forwards import hedge_ratio
    f = forward_rate()
    rates_fx = fx(np.linspace(0.85, 0.99, len(DATES) - 1))
    empty = pd.DataFrame(columns=['timestamp', 'asset', 'quantity', 'price'])
    common = build_strategy(empty, pd.DataFrame(index=DATES), rates_fx, {}, 'EUR', DATES)
    hedge = run(deal('buy', f).assign(buy_amount=8800.0 / f, sell_amount=8800.0), rates_fx)
    flows = pd.DataFrame({'timestamp': DATES[0], 'share_class': ['EUR', 'USD-H'], 'delta_shares': 100.0})
    classes = [ShareClass('EUR', 'EUR'), ShareClass('USD-H', 'USD')]
    history = run_fund(common, flows, classes, rates_fx, 'EUR', overlays={'USD-H': hedge})
    at_maturity = history.classes.loc[MATURITY]
    assert at_maturity.loc['USD-H', 'nav'] == pytest.approx(100 * 0.88 / f)
    assert at_maturity.loc['EUR', 'nav'] == pytest.approx(100.0)
    ratio = hedge_ratio(history, 'USD-H', hedge)
    assert ratio.iloc[0] == pytest.approx(discount_factors(RATES['EUR'], MATURITY, [DATES[0]]).iloc[0])


def test_share_of_a_hedged_class_is_exactly_attributed():
    """Proposition 3 with an overlay: a share of the hedged class holds its fraction of the fund and 1 / N of the
    hedge of its class, through a subscription to the EUR class that changes the fraction."""
    from fundshadow import ShareClass, run_fund
    from fundshadow.share import overlay_fraction, share_fees, share_fraction, transpose
    rates_fx = fx(np.linspace(0.85, 0.99, len(DATES) - 1))
    stock = pd.DataFrame({'STOCK': 100.0 + np.sin(np.arange(len(DATES)))}, index=DATES)
    bought = pd.DataFrame({'timestamp': [DATES[0]], 'asset': 'STOCK', 'quantity': 150.0, 'price': 100.0})
    common = build_strategy(bought, stock, rates_fx, {}, 'EUR', DATES)
    hedge = run(deal('buy', forward_rate()).assign(buy_amount=10000.0, sell_amount=8700.0), rates_fx)
    flows = pd.DataFrame({'timestamp': [DATES[0], DATES[0], DATES[20]], 'share_class': ['EUR', 'USD-H', 'EUR'],
                          'delta_shares': [100.0, 100.0, 50.0]})
    classes = [ShareClass('EUR', 'EUR', fee=0.01), ShareClass('USD-H', 'USD', fee=0.01)]
    history = run_fund(common, flows, classes, rates_fx, 'EUR', overlays={'USD-H': hedge})
    states = history.share_class('USD-H')
    nav = states['value'] / states['shares']  # fund currency
    pnl = 0.0
    for strategy, fraction in ((common, share_fraction(history, 'USD-H')), (hedge, overlay_fraction(history, 'USD-H'))):
        share = transpose(strategy, fraction)
        pnl += decompose(share.trades, share.closes, share.ratios).total['pnl_total']
    assert pnl - share_fees(history, 'USD-H').sum() == pytest.approx(nav.iloc[-1] - nav.iloc[0], rel=1e-9)


def test_flows_of_a_hedged_class_are_split_exactly():
    """A subscription to the hedged class, met by the perfect basket of stock (on the common assets, the net assets
    less the value of the hedge) and by the matching increase of the hedge (on the value of the class): the stock and
    the dollar leg are entirely flow-driven, and the split partitions each strategy. The euro leg is dealt at the
    forward rate of the day, not the rate of the first contract: it is not exactly the basket of the euro leg held,
    which only matters for the cost of the deal, nil at the market rate."""
    from fundshadow import ShareClass, flow_driven_trades, run_fund, split_flows
    rates_fx = fx(np.linspace(0.85, 0.99, len(DATES) - 1))
    stock = pd.DataFrame({'STOCK': 100.0 * (1 + 0.004 * np.arange(len(DATES)))}, index=DATES)
    k, day = 40, DATES[40]

    def fund(extra_stock, extra_usd):
        buys = pd.DataFrame({'timestamp': [DATES[0], day], 'asset': 'STOCK', 'quantity': [150.0, extra_stock],
                             'price': [100.0, stock['STOCK'].iloc[k]]})
        common = build_strategy(buys, stock, rates_fx, {}, 'EUR', DATES)
        deals = [deal('buy', forward_rate()).assign(buy_amount=10000.0, sell_amount=8700.0)]
        if extra_usd:
            f = forward_rate(day, rates_fx['USD'].iloc[k])
            deals.append(deal('buy', f).assign(timestamp=day, buy_amount=extra_usd, sell_amount=extra_usd * f))
        hedge = run(pd.concat(deals, ignore_index=True), rates_fx)
        flows = pd.DataFrame({'timestamp': [DATES[0], DATES[0], day], 'share_class': ['EUR', 'USD-H', 'USD-H'],
                              'delta_shares': 100.0})
        classes = [ShareClass('EUR', 'EUR'), ShareClass('USD-H', 'USD')]
        return common, hedge, run_fund(common, flows, classes, rates_fx, 'EUR', overlays={'USD-H': hedge})

    _, _, history = fund(0.0, 0.0)
    pool, cls = history.centralisations().loc[day], history.centralisations('USD-H').loc[day]
    assert history.fund.at[day, 'overlay_value'] != 0
    extra_stock = 150.0 * pool['flow'] / (pool['aum'] - pool['flow'])
    extra_usd = 10000.0 * cls['flow'] / (cls['aum'] - cls['flow'])
    common, hedge, history = fund(extra_stock, extra_usd)
    for strategy, centralisations in ((common, history.centralisations()), (hedge, history.centralisations('USD-H'))):
        windows = flow_driven_trades(strategy.trades, strategy.closes, centralisations, strategy.ratios)
        at_day = windows[windows['centralisation'] == day]
        exact = ~at_day['asset'].str.startswith('EUR@')
        assert exact.any() and np.allclose(at_day['sr_quantity'][exact], at_day['quantity'][exact], rtol=1e-9)
        assert (at_day['sr_quantity'] / at_day['quantity']).min() > 0.97
        assert at_day['sr_pnl'].abs().max() == pytest.approx(0.0, abs=1e-6)
        parts = split_flows(strategy, centralisations)
        pnl = [decompose(part.trades, part.closes, part.ratios).total['pnl_total']
               for part in (parts.flow_driven, parts.conviction, strategy)]
        assert pnl[0] + pnl[1] == pytest.approx(pnl[2], abs=1e-6)
