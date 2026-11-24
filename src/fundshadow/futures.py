"""Listed futures: positions, variation and initial margins, give-up to a clearing broker, expiry.

A futures contract costs nothing to enter. In the strategy (:mod:`fundshadow.portfolio`), a purchase of ``q``
contracts at ``F`` is a purchase of an asset whose price is ``F`` times the multiplier, funded by the cash of the
fund, which bears no interest: the position is worth ``q (F_t - F)`` times the multiplier net of its funding, exactly
the value of the contract, and its PnL splits into execution and holding PnL like any asset. The value of the asset
is the notional exposure of the fund.

The cash moves with the margins, between the fund and its margin account with the clearing broker
(:mod:`fundshadow.cash`):

* the variation margin settles the PnL of the positions at every valuation date. A gain is paid into the margin
  account, where it stays above the initial margin (the excess). A loss is taken from the excess first, and the rest
  is called and paid by the fund from its own cash (a transfer of kind 'call', which moves no account: the loss is
  already in the position of the future). The account thus never falls below the initial margin, as at a clearing
  broker, and the transfers do not change the value of the fund;
* the initial margin required on the open positions (an amount per contract set by the clearing house) is a transfer
  to the margin account when the positions grow, back when they shrink;
* the margins called at the close of a day are paid ``payment_lag`` business days later (the next morning by
  default): in between, the PnL due stays in the futures position and the cash at the custodian, and is a claim on
  the clearing broker (or a debt to it) that :func:`fundshadow.cash.exposures` adds to its exposure;
* with a give-up, the executing broker gives the trades up to the clearing broker (usually the prime broker), which
  holds the positions and the margins; without, the executing broker clears them.

The margin account must be an account of kind 'margin' of the clearing broker in the currency of the future: what it
holds is at risk if the broker defaults, unless it is segregated (:func:`fundshadow.cash.exposures`).

Usage::

    executions, prices, transfers = prepare_futures(futures, executions, prices, dates, accounts, give_up)
    prices = prices.join(account_prices(accounts, dates))
    currencies.update({future.asset: future.currency for future in futures})
    currencies.update({account.name: account.currency for account in accounts})
    executions = pd.concat([executions, transfer_executions(accounts, transfers, prices)])
    strategy = build_strategy(executions, prices, fx, currencies, 'EUR', dates)
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Future:
    """Static data of a futures contract.

    :param asset: identifier of the contract, its column in the prices
    :param currency: currency of the contract and of its margins
    :param multiplier: value of one point of the price for one contract (10 for the Euro Stoxx 50 future)
    :param initial_margin: initial margin per contract in its currency, a number or a Series by date
    :param expiry: last trading day: positions still open are closed at the close of that day (cash settlement)
    """
    asset: str
    currency: str
    multiplier: float
    initial_margin: object = 0.0
    expiry: pd.Timestamp = None

    def margin(self, date):
        if isinstance(self.initial_margin, pd.Series):
            value = self.initial_margin.sort_index().asof(date)
            return 0.0 if np.isnan(value) else value
        return self.initial_margin


def _margin_accounts(accounts):
    return {(account.counterparty, account.currency): account.name for account in accounts
            if account.kind == 'margin'}


def _account_currency(account, margin_accounts):
    """Currency of a margin account."""
    return next(currency for (_, currency), name in margin_accounts.items() if name == account)


def prepare_futures(futures, executions, prices, dates, accounts, give_up=None, payment_lag=1, holidays=None):
    """Executions, prices and margin transfers of futures.

    :param futures: list of :class:`Future`
    :param executions: executions of the futures, with columns ``timestamp``, ``asset``, ``quantity`` (contracts),
        ``price`` (as quoted), ``broker`` (executing broker) and optionally ``costs`` (local currency). Executions of
        other assets are returned unchanged
    :param prices: quoted prices of the futures (settlement prices), other columns unchanged
    :param dates: valuation dates, at which the margins are settled
    :param accounts: cash accounts (:class:`fundshadow.cash.CashAccount`), among them the margin accounts
    :param give_up: mapping from executing broker to clearing broker, for the brokers that give their trades up
    :param payment_lag: business days between the call of the margins, at the close of a valuation date, and their
        payment
    :param holidays: holidays of the clearing house (TARGET for Eurex), for the business days of the payments
    :return: ``(executions, prices, transfers)``: the executions in contracts at the price times the multiplier, with
        a ``clearer`` column and the closing trades at expiry; the prices times the multiplier; the transfers for
        :func:`fundshadow.cash.transfer_executions`, dated at their payment, with the columns ``due``
        (valuation date of the call) and ``margin`` ('variation' or 'initial')
    """
    dates = pd.DatetimeIndex(dates)
    futures = {future.asset: future for future in futures}
    margin_accounts = _margin_accounts(accounts)
    is_future = executions['asset'].isin(set(futures))
    other, executions = executions[~is_future], executions[is_future].copy()
    executions['timestamp'] = pd.to_datetime(executions['timestamp'])
    executions['clearer'] = executions['broker'].map(lambda broker: (give_up or {}).get(broker, broker))
    if 'costs' not in executions:
        executions['costs'] = 0.0
    executions['costs'] = executions['costs'].fillna(0.0)
    quoted = prices.reindex(prices.index.union(dates)).ffill()

    closing = []
    for asset, future in futures.items():
        if future.expiry is None or pd.Timestamp(future.expiry) > dates[-1]:
            continue
        expiry = pd.Timestamp(future.expiry)
        open_ = executions[(executions['asset'] == asset) & (executions['timestamp'].dt.normalize() <= expiry)]
        for clearer, position in open_.groupby('clearer')['quantity'].sum().items():
            if position != 0:
                closing.append({'timestamp': expiry, 'asset': asset, 'quantity': -position, 'costs': 0.0,
                                'price': quoted.at[expiry, asset], 'broker': clearer, 'clearer': clearer})
    if closing:
        executions = pd.concat([executions, pd.DataFrame(closing)], ignore_index=True)

    # variation margin and initial margin required, by margin account and date
    variations, requirements = {}, {}
    for (asset, clearer), trades in executions.groupby(['asset', 'clearer']):
        future = futures[asset]
        account = margin_accounts.get((clearer, future.currency))
        if account is None:
            raise ValueError('No margin account of {} in {} for {}'.format(clearer, future.currency, asset))
        close = quoted[asset].reindex(dates).to_numpy() * future.multiplier
        j = dates.searchsorted(trades['timestamp'], side='left')
        if (j == len(dates)).any():
            raise ValueError('Some trades of {} happen after the last valuation date'.format(asset))
        traded = pd.DataFrame({'j': j, 'quantity': trades['quantity'].to_numpy(float),
                               'price': trades['price'].to_numpy(float) * future.multiplier}).groupby('j')
        traded = {k: group for k, group in traded}
        variation = variations.setdefault(account, np.zeros(len(dates)))
        required = requirements.setdefault(account, np.zeros(len(dates)))
        position = 0.0
        for k in range(j.min(), len(dates)):
            if position:
                variation[k] += position * (close[k] - close[k - 1])
            if k in traded:
                group = traded[k]
                variation[k] += (group['quantity'] * (close[k] - group['price'])).sum()
                position += group['quantity'].sum()
            required[k] += abs(position) * future.margin(dates[k])
            if position == 0 and k >= j.max():
                break

    # the account holds the initial margin and the gains left in it (the excess): a loss is taken from the excess
    # first, the rest is called and paid by the fund from its own cash ('call': it moves no account, the loss being
    # already in the position of the future); the initial margin is paid by the fund and returned to it
    transfers = []
    for account, variation in variations.items():
        currency, required = _account_currency(account, margin_accounts), requirements[account]
        excess, held = 0.0, 0.0
        for k in range(len(dates)):
            amount = variation[k]
            if np.isnan(amount):
                amount = 0.0
            if amount > 0:
                transfers.append((dates[k], currency, account, amount, 'variation'))
                excess += amount
            elif amount < 0:
                taken = min(-amount, excess)
                if taken:
                    transfers.append((dates[k], account, currency, taken, 'variation'))
                    excess -= taken
                if -amount > taken:
                    transfers.append((dates[k], currency, account, -amount - taken, 'call'))
            change = required[k] - held
            if change:
                source, destination = (currency, account) if change > 0 else (account, currency)
                transfers.append((dates[k], source, destination, abs(change), 'initial'))
            held = required[k]

    executions['price'] = executions['price'] * executions['asset'].map(lambda asset: futures[asset].multiplier)
    prices = prices.copy()
    for asset, future in futures.items():
        if asset in prices:
            prices[asset] = prices[asset] * future.multiplier
    executions = pd.concat([other, executions], ignore_index=True).sort_values('timestamp', kind='stable')
    transfers = pd.DataFrame(transfers, columns=['due', 'source', 'destination', 'amount', 'margin'])
    holidays = pd.DatetimeIndex(holidays if holidays is not None else []).to_numpy().astype('datetime64[D]')
    paid = np.busday_offset(transfers['due'].to_numpy().astype('datetime64[D]'), payment_lag, roll='forward',
                            holidays=holidays)
    transfers.insert(0, 'timestamp', pd.DatetimeIndex(paid))
    return executions.reset_index(drop=True), prices, transfers
