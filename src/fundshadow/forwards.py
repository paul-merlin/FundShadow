"""FX forwards: legs, valuation, settlement at maturity.

A forward buying ``N`` units of a currency B against ``K N`` units of a currency A at the maturity ``T`` is held as
two zero-coupon legs maturing at ``T``: long ``N`` units of the leg in B, short ``K N`` units of the leg in A. The
price of a leg, in its currency, is its discount factor to ``T``, and 1 from ``T``. Its value is therefore
``N DF_B S_B - K N DF_A S_A = N DF_A S_A (F - K)``, ``F`` being the forward rate of covered interest parity: the
value of the contract. In the decomposition of its PnL:

* the execution PnL of the legs is the difference between the rate dealt ``K`` and the forward rate of the market at
  the close, the cost of the forward points;
* their holding PnL is the change of the spot rates and the carry (the difference between the interest rates).

Both legs are settled in the fund currency: the forward costs nothing when it is dealt at the market rate. At
maturity, the legs are sold at 1, the value of the contract being then paid in the fund currency (``'net'``
settlement, as when a hedge is rolled), or each leg in its own currency (``'physical'``: the fund receives B and
pays A).

The discount factors come from the money market rates of the currencies (``rates``), or are supplied as the prices
of the legs, which take priority.

Usage::

    executions, legs, currencies = prepare_forwards(deals, dates, fx, 'EUR', rates)
    strategy = build_strategy(executions, legs, fx, currencies, 'EUR', dates)
"""
import numpy as np
import pandas as pd

BASES = {'GBP': 365.0}


def leg_asset(currency, maturity):
    """Identifier of the leg of the forwards in ``currency`` maturing at ``maturity``."""
    return '{}@{:%Y-%m-%d}'.format(currency, pd.Timestamp(maturity))


def discount_factors(rates, maturity, dates, basis=360.0):
    """Discount factors to ``maturity`` at ``dates`` from a money market rate (simple, ACT/``basis``), the rate of a
    date being the one known at that date; 1 from the maturity."""
    dates, maturity = pd.DatetimeIndex(dates), pd.Timestamp(maturity)
    rate = rates.sort_index().reindex(rates.index.union(dates)).ffill().reindex(dates).to_numpy()
    days = (maturity - dates).days.to_numpy().astype(float)
    factors = 1.0 / (1.0 + rate * np.maximum(days, 0.0) / basis)
    return pd.Series(np.where(days > 0, factors, 1.0), index=dates)


def prepare_forwards(deals, dates, fx, fund_currency, rates=None, prices=None, settlement='net', bases=None):
    """Executions and prices of the legs of FX forwards.

    :param deals: DataFrame with columns ``timestamp``, ``buy_currency``, ``buy_amount``, ``sell_currency``,
        ``sell_amount`` (positive amounts exchanged at maturity) and ``maturity``
    :param fx: exchange rates (see :mod:`fundshadow.portfolio`), at whose close the legs are settled
    :param rates: mapping from currency to its money market rate by date, decimal, for the discount factors
    :param prices: supplied prices of the legs (discount factors, columns named by :func:`leg_asset`)
    :param settlement: 'net' (the value of the contract paid in the fund currency at maturity) or 'physical'
    :param bases: day count basis by currency, 360 by default (365 for GBP)
    :return: ``(executions, prices, currencies)`` for :func:`fundshadow.portfolio.build_strategy`
    """
    if settlement not in ('net', 'physical'):
        raise ValueError("settlement must be 'net' or 'physical'")
    dates = pd.DatetimeIndex(dates)
    bases = {**BASES, **(bases or {})}
    rate = fx.reindex(fx.index.union(dates)).ffill()
    rate = rate.div(rate[fund_currency], axis=0)
    deals = deals.assign(timestamp=pd.to_datetime(deals['timestamp']), maturity=pd.to_datetime(deals['maturity']))

    legs, currencies = {}, {}
    for side in ('buy', 'sell'):
        for currency, maturity in zip(deals[side + '_currency'], deals['maturity']):
            asset = leg_asset(currency, maturity)
            currencies[asset] = currency
            if asset in legs:
                continue
            if prices is not None and asset in prices:
                legs[asset] = prices[asset].reindex(prices.index.union(dates)).ffill().reindex(dates)
                legs[asset][dates >= maturity] = 1.0
            elif rates is not None and currency in rates:
                legs[asset] = discount_factors(rates[currency], maturity, dates, bases.get(currency, 360.0))
            else:
                raise ValueError('No price of the leg {}: give the rates of {} or its prices'.format(asset, currency))
    legs = pd.DataFrame(legs, index=dates)

    rows = []
    for deal in deals.itertuples():
        day = deal.timestamp.normalize()
        buy, sell = leg_asset(deal.buy_currency, deal.maturity), leg_asset(deal.sell_currency, deal.maturity)
        spot_buy, spot_sell = rate[deal.buy_currency].asof(day), rate[deal.sell_currency].asof(day)
        price_buy = legs[buy].asof(day)
        # the price of the sell leg makes the deal cost nothing: its difference with the discount factor of the
        # market is the cost of the rate dealt
        price_sell = deal.buy_amount * price_buy * spot_buy / (deal.sell_amount * spot_sell)
        rows.append((deal.timestamp, buy, deal.buy_amount, price_buy, fund_currency, spot_buy))
        rows.append((deal.timestamp, sell, -deal.sell_amount, price_sell, fund_currency, spot_sell))
    executions = pd.DataFrame(rows, columns=['timestamp', 'asset', 'quantity', 'price', 'settlement_currency', 'fx'])

    # settlement at maturity: the legs still held are sold at 1
    closing = []
    for asset, group in executions.groupby('asset'):
        maturity = pd.Timestamp(asset.split('@')[1])
        if maturity > dates[-1]:
            continue
        position = group.loc[group['timestamp'].dt.normalize() <= maturity, 'quantity'].sum()
        if position:
            currency = currencies[asset]
            if settlement == 'net':
                closing.append((maturity, asset, -position, 1.0, fund_currency, rate[currency].asof(maturity)))
            else:
                closing.append((maturity, asset, -position, 1.0, currency, 1.0))
    if closing:
        executions = pd.concat([executions, pd.DataFrame(closing, columns=executions.columns)], ignore_index=True)
    return executions.sort_values('timestamp', kind='stable').reset_index(drop=True), legs, currencies


def hedge_ratio(history, share_class, overlay):
    """Hedge ratio of a hedged share class at each valuation date: the value of the legs of its overlay in the
    currency of the class (forwards buying that currency) over the value of the class, both in the fund currency.

    :param history: result of :func:`fundshadow.fund.run_fund`
    :param overlay: the strategy of the hedge of the class
    """
    from fundshadow.attribution import holdings
    currency = history.share_classes[share_class].currency
    held = holdings(overlay.trades, overlay.closes, overlay.ratios)
    legs = [asset for asset in held.columns if asset.startswith(currency + '@')]
    hedged = (held[legs] * overlay.closes[legs]).sum(axis=1)
    return hedged / history.share_class(share_class)['value']
