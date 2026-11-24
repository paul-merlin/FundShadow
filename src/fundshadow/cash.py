"""Cash accounts of the fund: interest, transfers, margin accounts and counterparty exposure.

The cash of the fund in its own currency is the numeraire of the strategy (:mod:`fundshadow.portfolio`): it bears no
interest. Any other cash account, at the custodian, at a broker or at a clearing house, in the fund currency or not,
is an asset of the strategy:

* its unit is one unit of its currency deposited at the start of the history, and its price, in its currency, is an
  accumulation index that compounds the interest rate of the account every day (:func:`account_prices`). The interest
  is a holding PnL of the account, and so is its exchange rate when its currency is not the fund currency;
* a transfer of cash (a margin call paid or returned, collateral posted) is a trade of the accounts at their index
  (:func:`transfer_executions`), settled in their currency: a transfer from the fund's own cash in the fund currency
  is funded by the numeraire, from a foreign currency by the fund's balance in that currency;
* cash deposited with a counterparty is lost in part if it defaults, unless it is protected (segregated from the
  assets of the counterparty, or netted against what the fund owes it under a collateral agreement): a default is a
  fall of the index of its unprotected accounts to the recovery rate (``defaults`` of :func:`account_prices`), and
  :func:`exposures` gives the amounts at risk by counterparty.

Usage::

    prices = prices.join(account_prices(accounts, dates))
    currencies.update({account.name: account.currency for account in accounts})
    executions = pd.concat([executions, transfer_executions(accounts, transfers, prices)])
    strategy = build_strategy(executions, prices, fx, currencies, 'EUR', dates)
    exposures(strategy, accounts)
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fundshadow.attribution import holdings

BASES = {'ACT/360': 360.0, 'ACT/365F': 365.0}
KINDS = ('custody', 'margin', 'collateral')


@dataclass
class CashAccount:
    """A cash account of the fund.

    :param name: identifier of the account, its column in the prices (not a currency code)
    :param currency: currency of the account
    :param counterparty: institution holding the cash (custodian, broker, clearing member)
    :param kind: 'custody', 'margin' (initial and variation margins of listed derivatives) or 'collateral' (posted
        under a collateral agreement for OTC derivatives)
    :param rates: history of the reference rate of the account (ESTR, SOFR...), decimal rates indexed by date: the
        rate of a day applies until the next date of the history. None for an account without interest
    :param spread: margin over the reference rate (-0.001 for ESTR - 10 bp), or the fixed rate without ``rates``
    :param day_count: 'ACT/360' or 'ACT/365F'
    :param protected: True when the cash is not at risk if the counterparty defaults: segregated from its assets, or
        netted against what the fund owes it
    """
    name: str
    currency: str
    counterparty: str
    kind: str = 'custody'
    rates: pd.Series = None
    spread: float = 0.0
    day_count: str = 'ACT/360'
    protected: bool = False

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError('kind must be one of {}'.format(KINDS))
        if self.day_count not in BASES:
            raise ValueError('day_count must be one of {}'.format(tuple(BASES)))
        if self.name == self.currency:
            raise ValueError('The name of an account must not be a currency code: {}'.format(self.name))

    def index(self, dates):
        """Accumulation index at ``dates``, 1 at the first one. Interest is compounded at every date of the rate
        history (and of ``dates``), over calendar days."""
        dates = pd.DatetimeIndex(dates)
        days = dates
        if self.rates is not None:
            rates = self.rates.sort_index()
            days = days.union(rates.index[(rates.index > dates[0]) & (rates.index < dates[-1])])
            rate = rates.reindex(rates.index.union(days)).ffill().reindex(days).to_numpy()[:-1]
            if np.isnan(rate).any():
                raise ValueError('No rate of the account {} before {:%Y-%m-%d}'.format(self.name, dates[0]))
        else:
            rate = np.zeros(len(days) - 1)
        nights = np.diff(days.to_numpy().astype('datetime64[D]')).astype(float)
        growth = np.cumprod(np.concatenate([[1.0], 1.0 + (rate + self.spread) * nights / BASES[self.day_count]]))
        return pd.Series(growth, index=days).reindex(dates)


def account_prices(accounts, dates, defaults=None):
    """Prices of the accounts in their currency at ``dates``: their accumulation index.

    :param defaults: defaults of counterparties, as a mapping from counterparty to ``(date, recovery)``: from that
        date, the unprotected accounts held with the counterparty are worth ``recovery`` (0.4 for 40%) of their
        balance, and bear no more interest
    """
    dates = pd.DatetimeIndex(dates)
    columns = {}
    for account in accounts:
        index = account.index(dates)
        default = (defaults or {}).get(account.counterparty)
        if default is not None and not account.protected:
            date, recovery = pd.Timestamp(default[0]), default[1]
            after = index.index >= date
            if after.any():
                index[after] = index[~after].iloc[-1] * recovery if (~after).any() else recovery
        columns[account.name] = index
    return pd.DataFrame(columns, index=dates)


def transfer_executions(accounts, transfers, prices):
    """Executions of cash transfers between the accounts.

    :param transfers: DataFrame with columns ``timestamp``, ``source`` and ``destination`` (an account name, or a
        currency code for the fund's own cash in that currency) and ``amount`` (positive, in the currency of the
        accounts, which must be the same)
    :param prices: prices of the accounts (:func:`account_prices`), up to the last valuation date: transfers after it
        are not paid within the history, and are left out
    :return: executions for :func:`fundshadow.portfolio.build_strategy`, the units of the accounts bought or sold at
        their index
    """
    accounts = {account.name: account for account in accounts}
    index = prices[list(accounts)].sort_index()
    rows = []
    for transfer in transfers.itertuples():
        timestamp = pd.Timestamp(transfer.timestamp)
        if timestamp > index.index[-1] or getattr(transfer, 'margin', None) == 'call':
            continue  # after the history, or a margin call paid from the fund's own cash, which moves no account
        legs = [(transfer.source, -1.0), (transfer.destination, 1.0)]
        currencies = {accounts[name].currency if name in accounts else name for name, _ in legs}
        if len(currencies) != 1:
            raise ValueError('A transfer must stay in one currency: {} to {}'.format(*[name for name, _ in legs]))
        for name, sign in legs:
            if name not in accounts:
                continue  # the fund's own cash: the settlement of the other leg
            price = index[name].asof(timestamp.normalize())
            if np.isnan(price):
                raise ValueError('No price of the account {} at {}'.format(name, timestamp))
            rows.append((timestamp, name, sign * transfer.amount / price, price))
    return pd.DataFrame(rows, columns=['timestamp', 'asset', 'quantity', 'price'])


def exposures(strategy, accounts, aum=None, pending=None):
    """Balances of the accounts in the fund currency at each valuation date, and what is at risk by counterparty.

    :param strategy: strategy including the accounts (:func:`fundshadow.portfolio.build_strategy`)
    :param aum: net assets of the fund by date (``FundHistory.fund['aum']``), to express the exposures in percent
    :param pending: margins called at a valuation date (column ``due``) and paid later (``timestamp``), from
        :func:`fundshadow.futures.prepare_futures`. Until they are paid, the variation margins are claims on the
        counterparty (gains) or debts netted against its accounts (losses), and the initial margins it returns are
        claims on it; an initial margin not paid yet is not counted
    :return: DataFrame indexed by date with a column per account (``balance``), then per counterparty, with
        ``pending``, the transfers due (``pending``), the sum of its unprotected accounts and of the transfers due
        (``at_risk``) and, with ``aum``, its ratio to the net assets (``ratio``)
    """
    names = [account.name for account in accounts]
    held = holdings(strategy.trades, strategy.closes, strategy.ratios).reindex(columns=names, fill_value=0.0)
    balance = held * strategy.closes.reindex(columns=names)
    parties = sorted({account.counterparty for account in accounts})
    at_risk = pd.DataFrame(0.0, index=balance.index, columns=parties)
    for account in accounts:
        if not account.protected:
            at_risk[account.counterparty] += balance[account.name]
    parts = {'balance': balance}
    if pending is not None and len(pending):
        parts['pending'] = _pending(pending, accounts, strategy)
        at_risk += parts['pending']
    parts['at_risk'] = at_risk
    if aum is not None:
        parts['ratio'] = at_risk.div(aum.reindex(balance.index), axis=0)
    return pd.concat(parts, axis=1)


def _pending(transfers, accounts, strategy):
    """Margins called and not paid yet at each valuation date, by counterparty, in the fund currency: positive when
    due by the counterparty, negative for the variation margins due to it."""
    dates = strategy.closes.index
    by_name = {account.name: account for account in accounts}
    called = dates.searchsorted(pd.to_datetime(transfers['due']), side='left')
    paid = dates.searchsorted(pd.to_datetime(transfers['timestamp']), side='left')
    due = pd.DataFrame(0.0, index=dates, columns=sorted({account.counterparty for account in accounts}))
    for transfer, start, end in zip(transfers.itertuples(), called, paid):
        kind = getattr(transfer, 'margin', 'variation')
        if kind == 'call':
            account, sign = by_name.get(transfer.destination), -1.0  # a loss called, owed to the counterparty
        elif kind == 'variation':
            # a gain is paid to the account by the counterparty, a loss taken from it
            account, sign = ((by_name[transfer.destination], 1.0) if transfer.destination in by_name
                             else (by_name.get(transfer.source), -1.0))
        elif transfer.source in by_name:
            account, sign = by_name[transfer.source], 1.0  # an initial margin returned
        else:
            continue  # an initial margin not paid yet is not a debt of the fund on the default of the counterparty
        if account is None:
            continue
        rows = np.arange(start, end)
        fx = strategy.closes[account.currency].to_numpy()[rows] if account.currency in strategy.closes else 1.0
        due.iloc[rows, due.columns.get_loc(account.counterparty)] += sign * transfer.amount * fx
    return due
