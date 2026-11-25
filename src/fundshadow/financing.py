"""Securities financing: repurchase agreements, reverse repurchase agreements and securities lending.

A financing contract moves cash for a time against securities. As a cash account (:mod:`fundshadow.cash`), the cash
leg is an asset of the strategy priced by an accumulation index at the rate of the contract:

* a **repo** (the fund sells securities and buys them back): the fund borrows the cash. The contract is a position
  sold at its start and bought back at its end, at its index: a debt that grows at the repo rate. The securities
  given stay among the positions of the fund, which keeps their risk;
* a **reverse repo** (the fund buys securities and sells them back): the fund lends the cash, a claim that grows at
  the rate. The securities received are collateral, not positions;
* **securities lending**: the securities lent stay among the positions. A collateral received in cash is a debt to
  the borrower, at the rebate rate, as a repo; the lending fee is an income entered with the charges of the fund
  (:func:`fundshadow.fund.run_fund`), negative.

The cash borrowed is then in the fund: what it buys is among the executions, so the leverage it creates is in the
positions (Annex I of Regulation 231/2013). The debts and claims are cash for the leverage
(:func:`leverage_kinds`): excluded from the gross method, a debt counting nothing in the commitment. Only the
collateral received in securities and reused (sold under a repo or lent again) adds an exposure, its market value
(:func:`reused_collateral`, for ``financing`` of :func:`fundshadow.leverage.exposures`).

:func:`counterparty_exposures` gives the exposure to each counterparty (what it would keep if it defaulted: the
securities given beyond the cash received, the cash lent beyond the collateral received), and
:func:`financing_ladder` the cash paid or received at the end of the contracts, for the liquidity
(:func:`fundshadow.liquidity.combine`).

Usage::

    executions_f, prices_f, currencies_f = prepare_financing(contracts, dates)
    executions = pd.concat([executions, executions_f])
    prices = prices.join(prices_f, how='outer')
    currencies.update(currencies_f)
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fundshadow.cash import CashAccount

KINDS = ('repo', 'reverse_repo', 'lending')
#: sign of the cash position of the fund: a debt for a repo and the cash collateral of a loan of securities
SIGNS = {'repo': -1.0, 'reverse_repo': 1.0, 'lending': -1.0}


@dataclass
class FinancingContract:
    """A repo, a reverse repo or a loan of securities.

    :param name: identifier of the contract, its column in the prices
    :param kind: 'repo', 'reverse_repo' or 'lending'
    :param counterparty: the other party
    :param currency: currency of the cash
    :param cash: cash borrowed (repo), lent (reverse repo) or received as collateral (lending; 0 for a collateral
        in securities only)
    :param rate: repo rate, or rebate rate paid on the cash collateral, fixed, decimal
    :param start: first day; ``end`` the last one, None for an open contract (ended on demand)
    :param security: the security given (repo) or lent (lending), and its ``quantity``
    :param collateral: the security received as collateral (reverse repo, lending), its ``collateral_quantity``, and
        ``reused`` when the fund sold it under a repo or lent it again
    """
    name: str
    kind: str
    counterparty: str
    currency: str
    cash: float
    start: object
    rate: float = 0.0
    end: object = None
    security: str = None
    quantity: float = 0.0
    collateral: str = None
    collateral_quantity: float = 0.0
    reused: bool = False
    day_count: str = 'ACT/360'

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError('kind must be one of {}'.format(KINDS))
        self.start = pd.Timestamp(self.start).normalize()
        self.end = None if self.end is None else pd.Timestamp(self.end).normalize()
        if self.end is not None and self.end <= self.start:
            raise ValueError('The contract {} ends before it starts'.format(self.name))

    def index(self, dates):
        """Accumulation index of the cash at ``dates`` (1 at the first one), at the rate of the contract."""
        account = CashAccount(self.name, self.currency, self.counterparty, kind='collateral', spread=self.rate,
                              day_count=self.day_count)
        return account.index(dates)

    def live(self, date):
        date = pd.Timestamp(date)
        return self.start <= date and (self.end is None or date < self.end)


def _days(contract, dates):
    days = pd.DatetimeIndex(dates).union([contract.start])
    if contract.end is not None:
        days = days.union([contract.end])
    return days


def prepare_financing(contracts, dates):
    """Executions and prices of the cash legs of the contracts.

    :param dates: valuation dates of the fund
    :return: ``(executions, prices, currencies)``: the opening and closing of each contract (its end, if before the
        last valuation date) settled in its currency, the index of each contract by date, and its currency
    """
    dates = pd.DatetimeIndex(dates)
    rows, columns, currencies = [], {}, {}
    for contract in contracts:
        if contract.start < dates[0] or contract.start > dates[-1]:
            raise ValueError('The contract {} starts outside the valuation dates'.format(contract.name))
        index = contract.index(_days(contract, dates))
        columns[contract.name] = index
        currencies[contract.name] = contract.currency
        units = SIGNS[contract.kind] * contract.cash / index[contract.start]
        if units == 0:
            continue
        rows.append((contract.start, contract.name, units, index[contract.start], contract.currency))
        if contract.end is not None and contract.end <= dates[-1]:
            rows.append((contract.end, contract.name, -units, index[contract.end], contract.currency))
    executions = pd.DataFrame(rows, columns=['timestamp', 'asset', 'quantity', 'price', 'settlement_currency'])
    prices = pd.DataFrame(columns).sort_index()
    return executions, prices, currencies


def leverage_kinds(contracts):
    """Kinds of the cash legs for :func:`fundshadow.leverage.exposures`: cash, a debt counting nothing in the
    commitment, a claim counting as cash."""
    return {contract.name: 'cash' for contract in contracts}


def _price(prices, asset, date):
    if asset is None:
        return 0.0
    if asset not in prices:
        raise ValueError('No price of {}'.format(asset))
    return float(prices[asset].loc[:pd.Timestamp(date)].ffill().iloc[-1])


def _rate(fx, currency, fund_currency, date):
    if fx is None or currency == fund_currency:
        if fx is None and fund_currency is not None and currency != fund_currency:
            raise ValueError('The exchange rates are needed for {}'.format(currency))
        return 1.0
    row = fx.loc[:pd.Timestamp(date)].ffill().iloc[-1]
    return float(row[currency] / row[fund_currency])


def _cash(contract, date):
    """Cash due at ``date``, interest included, in the currency of the contract."""
    index = contract.index(pd.DatetimeIndex([contract.start, pd.Timestamp(date)]).unique())
    return contract.cash * index.iloc[-1] / index.iloc[0]


def reused_collateral(contracts, prices, date):
    """Market value of the collateral received in securities and reused, by contract (``'collateral of <name>'``):
    an exposure (Annex I).

    :param prices: prices of the securities in the fund currency (dates x assets)
    """
    values = {'collateral of ' + contract.name: contract.collateral_quantity * _price(prices, contract.collateral, date)
              for contract in contracts if contract.reused and contract.collateral and contract.live(date)}
    return pd.Series(values, dtype=float)


def counterparty_exposures(contracts, prices, date, fund_currency=None, fx=None):
    """Exposure to each counterparty at ``date``, in the fund currency: what the fund loses if it defaults, before any
    recovery. Repo: the securities given less the cash owed; reverse repo: the cash lent less the collateral
    received; lending: the securities lent less the collateral received, cash and securities. Negative when the
    counterparty is the one exposed.

    :param prices: prices of the securities in the fund currency (dates x assets)
    :return: Series by counterparty
    """
    exposure = {}
    for contract in contracts:
        if not contract.live(date):
            continue
        cash = _cash(contract, date) * _rate(fx, contract.currency, fund_currency or contract.currency, date)
        given = contract.quantity * _price(prices, contract.security, date)
        received = contract.collateral_quantity * _price(prices, contract.collateral, date)
        if contract.kind == 'repo':
            value = given - cash
        elif contract.kind == 'reverse_repo':
            value = cash - received
        else:
            value = given - cash - received
        exposure[contract.counterparty] = exposure.get(contract.counterparty, 0.0) + value
    return pd.Series(exposure, dtype=float)


def financing_ladder(contracts, date, fund_currency=None, fx=None, holidays=None):
    """Cash received (positive) or paid at the end of the contracts live at ``date``, by date, in the fund currency
    at the rate of ``date``. An open contract can end on demand: it is due the next business day.

    :return: DataFrame indexed by payment date, one column per contract
    """
    date = pd.Timestamp(date)
    closed = np.array(list(holidays or []), dtype='datetime64[D]')
    tomorrow = pd.Timestamp(np.busday_offset(np.datetime64(date.date(), 'D'), 1, roll='forward', holidays=closed))
    columns = {}
    for contract in contracts:
        if not contract.live(date) or contract.cash == 0:
            continue
        end = contract.end if contract.end is not None else tomorrow
        # a debt is paid back (negative), a claim received (positive), interest included
        amount = SIGNS[contract.kind] * _cash(contract, end)
        amount *= _rate(fx, contract.currency, fund_currency or contract.currency, date)
        columns[contract.name] = pd.Series({end: amount})
    ladder = pd.DataFrame(columns).fillna(0.0).sort_index()
    ladder.index.name = 'payment_date'
    return ladder
