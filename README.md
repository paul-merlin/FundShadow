# FundShadow

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25477042.svg)](https://doi.org/10.5281/zenodo.25477042)

FundShadow rebuilds the NAV of an open-ended fund from its transactions, as a shadow NAV does, and attributes its
performance down to the investor, including the cost of investor flows.

Companion code of *Who Pays for Investor Flows? Transaction-Based Attribution of Fund Performance at the Investor
Level* (P. Merlin, 2026), [SSRN 7743858](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7743858). Work in
progress.

* [docs/conventions.md](docs/conventions.md): how the fund is represented, and how each instrument (bonds, cash,
  futures, forwards, options, swaps, CDS) is reduced to the same engine of trades, closes and events.
* [docs/paper_map.md](docs/paper_map.md): each equation and proposition of the paper, and the function that computes
  it.

## What it does

* `portfolio`: the investment strategy of the fund, as a set of trades in the fund currency, from its executions in
  local currency: net prices (costs included), settlement legs in foreign currencies, corporate actions booked as
  fictitious trades at the close of their ex-date, price lags of target funds.
* `bonds`: fixed-rate bonds, floating-rate bonds (a term rate such as Euribor, or an overnight rate such as €STR
  compounded over the period, plus a spread, from the history of the index) and inflation-linked bonds (OAT€i,
  BTP€i, TIPS: coupon and redemption indexed, floored at par), valued at their dirty price, orders in price or in
  yield, coupons and redemption booked as corporate actions; ex-coupon periods (gilts), amortizing bonds and calls
  exercised by the issuer; accrued interest at the settlement date (market convention) or at the valuation date
  (fund accounting). Needs QuantLib (the `pricing` extra, see [Install and run](#install-and-run)).
* `stress`: stress scenarios (prices by asset or asset class, exchange rates, volumes, redemptions, a run on the
  target funds or their gates), with the orders the shock triggers, the margin, collateral and haircut calls it
  brings, the tools of the fund (swing pricing, redemptions in kind, gate), the cash available date by date to pay
  the redemptions (cash, margins, listed assets, target funds, financing), their coverage and the leverage after the
  shock; historical shocks from a past period.
* `financing`: repos, reverse repos and securities lending, their cash legs at the repo or rebate rate, the
  collateral received and reused, the exposure to each counterparty and the cash due at the end of the contracts.
* `cash`: cash accounts other than the fund's own cash (custodian, broker, margin and collateral accounts, in any
  currency) as assets valued at an accumulation index of their interest rate (ESTR - 10 bp...); cash transfers and
  margin calls as trades; the cash at risk by counterparty, unless segregated or netted, and the loss if it defaults.
* `futures`: listed futures as assets funded by the cash of the fund, their variation and initial margins paid to
  the margin account of the clearing broker the next business day, with or without give-up, and their cash
  settlement at expiry; the margins called and not paid yet count in the exposure to the broker.
* `forwards`: FX forwards as two zero-coupon legs valued at their discount factors (supplied, or from money market
  rates): the execution PnL is the cost of the forward points dealt, the holding PnL the spot rate and the carry;
  settled net or physically at maturity; the hedge ratio of a hedged share class.
* `options`: listed options valued at their supplied prices or with QuantLib (Black-76 on a future,
  Black-Scholes-Merton on a stock or an index, finite differences for American options and discrete dividends), their
  delta exposure, and their exercise, cash or physical, at expiry or before (exercises and assignments).
* `curves`: interest rate curves bootstrapped every day with QuantLib from market quotes (overnight indexed swaps
  for ESTR, SOFR or SONIA; deposit and swaps for Euribor, discounted on the overnight curve), or supplied as zero
  rates.
* `swaps`: interest rate swaps (term or overnight floating leg) valued on these curves, single or dual curve, or at
  supplied values; net coupons as distributions, unwinds at their value.
* `credit`: credit default swaps, single-name or on an index (iTraxx, CDX), valued from the spread (QuantLib), from
  the price (CDX High Yield) or at supplied values; premiums received or paid, credit events settled at the recovery
  of the auction with the accrued premium, an index going on with the names left.
* `attribution`: exact decomposition of the PnL of any sub-strategy into execution and holding PnL, and of the holding
  PnL into static and timing PnL, additive over any partition of the trades and over sub-periods; significance of the
  timing PnL.
* `fund`: share classes, management fees, observed charges, overlays of single classes (currency hedges),
  centralisations and NAV, valued daily, weekly or monthly.
* `inventory`: the fund started from an audited inventory (positions, shares and NAV of each class, state of the
  performance fee) instead of its launch, so that only the data since that date are needed; the inventory
  computed by the toolbox at a date, to reconcile it with the audited one.
* `fees`: performance fees provisioned at each NAV (indexed asset, reference NAV or high-water mark, against an index
  and/or a hurdle, five-year catch-up of underperformance, crystallisation on redemptions), following the AFG-AFTI
  guide and the ESMA guidelines.
* `equalisation`: equalisation of a high-water mark performance fee, lot by lot: equalisation credits of the
  subscriptions above the high-water mark, converted into shares at the crystallisation, and debits of those below
  it, paid by redeeming shares, so that each investor pays the fee on its own performance.
* `custody`: the custody view, by settlement date beside the administrator view by trade date: settlement cycles
  by market (T+1 in the US, T+2 in Europe until October 2027), trades pending settlement, failed settlements,
  settlement exposure by counterparty (replacement cost under delivery versus payment, the whole amount
  otherwise), settled positions and cash by currency, receivables of the corporate actions until their payment
  date, cash ladder, CSDR penalties of the failed settlements, market claims.
* `target_funds`: the dealing terms of the target funds (NAV dates, cut-off, notice period, settlement cycles for
  subscriptions and redemptions, gates at the level of the fund or of the investor, lock-ups lot by lot,
  redemption fees, suspensions, side pockets), when an order is dealt and paid, and the cash a portfolio of target
  funds pays back, date by date, in a run.
* `liquidity`: days to sell each position at a participation in its average daily volume, stressed or not, the
  cash freed day by day (each position at its own pace, or pro rata), the buckets of days of the AIFMD reporting,
  and the participation the fund actually took, from its executions.
* `leverage`: the exposure of each position as the rules convert it (notional of futures, swaps and CDS, foreign
  leg of FX forwards, delta of options), and the leverage by the gross and commitment methods of the AIFMD and the
  commitment approach of the UCITS rules, with netting, hedging sets, duration netting and the reinvestment of
  collateral; tests of the hedges claimed (same asset class, reduction of risk, in stress) and of the exemptions.
* `orders`: the orders placed and not executed yet (stop, limit, stop-limit, market), where they rest (order book
  of the exchange, broker, not sent), and a price shock with the orders it triggers, gradual or in a gap.
* `checks`: the checks of the inputs, each problem with its fix (missing prices, time zones, the midnight
  pitfall, split ratios that the prices do not show...), and the reconciliation of the rebuilt NAV with the official
  one, with the dates where a gap enters. For whoever maps the data of a real fund, a developer or an AI assistant,
  `docs/agents.md` gives the pipeline, the inputs and the pitfalls.
* `share`: the share-portfolio, which carries any attribution of the fund over to the return of one share, without
  linking: the PnL of the transposed strategy minus the fees charged to the share is exactly the change of its NAV.
* `flows`: the trades driven by investor flows (perfect basket), split from the conviction trades into two
  strategies; the loss of the flow-driven strategy is the dilution borne by the investors in place.

## Cite

If you use FundShadow, please cite the paper it implements (`CITATION.cff`): P. Merlin (2026), *Who Pays for
Investor Flows? Transaction-Based Attribution of Fund Performance at the Investor Level*, SSRN 7743858.

To cite the software itself: P. Merlin (2026), *FundShadow*, Zenodo,
[doi:10.5281/zenodo.25477042](https://doi.org/10.5281/zenodo.25477042) (all versions; version 0.1.1:
[doi:10.5281/zenodo.25477043](https://doi.org/10.5281/zenodo.25477043)).

## Install and run

FundShadow is not on PyPI yet. To use it as a package, install it from GitHub (the `pricing` extra adds
QuantLib, for bonds, options, curves, swaps and CDS):

```
pip install "fundshadow[pricing] @ git+https://github.com/paul-merlin/FundShadow"
```

To run the tests and the examples, clone the repository:

```
git clone https://github.com/paul-merlin/FundShadow.git
cd FundShadow
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[test]"      # .venv/bin/python on Linux and macOS; installs QuantLib
.venv/Scripts/python -m pytest
.venv/Scripts/python examples/walkthrough.py
.venv/Scripts/python examples/bond_fund.py
.venv/Scripts/python examples/fund_of_funds.py
```

The documentation (conventions, map from the paper, examples, and the reference of every module, from the
docstrings) builds with Sphinx:

```
.venv/Scripts/python -m pip install -e ".[docs]"
.venv/Scripts/python -m sphinx -W docs docs/_build      # then open docs/_build/index.html
```

`examples/walkthrough.py` runs every step on an invented fund (`examples/make_data.py` writes its data to
`examples/data`): six stocks in euros, pounds and Swiss francs, a dividend, a split, a euro class and a dollar class
with a performance fee, and baskets traded at a spread when investors subscribe or redeem. It prints the attribution
of the fund and of one share, checks that the change of NAV of the share is fully explained, and measures the
dilution: about 18 basis points of the net flows, the spread and brokerage built into the data.

Two more examples generate their own invented data:

* `examples/bond_fund.py`: a bond fund with government bonds, a corporate FRN and Bund futures given up to a
  clearing broker, and a dollar class hedged by monthly FX forwards. It prints the attribution by category, the
  hedge ratio, the cash at risk with the clearing broker, the dilution, and checks Proposition 3 for one share of the
  hedged class, hedge included.
* `examples/fund_of_funds.py`: a fund of funds valued with the NAVs of its target funds of the day before, while it
  trades them at the NAV of the day. Its flow-driven orders then gain or lose against the valuation, so the dilution
  has either sign; valued without the lag, only the costs of the ETF trades remain.

## Data conventions

* Valuation dates are timestamps at the close. A trade or a flow belongs to the first valuation date at or after its
  timestamp: with valuation dates at midnight, give the trades of a day at midnight too, or give the valuation dates
  with the time of the close.
* Exchange rates are the value of one unit of each currency in a common numeraire (euros per unit, for instance).
* Corporate actions are given by what the holder receives per share held at the ex-date: shares, dividend, tax
  withheld, cash paid, spun-off shares; the ratio of the paper is derived from them. See section 4 of
  `docs/conventions.md`.
* Flows are numbers of shares created or cancelled, at the rebuilt NAV, or at the official NAV when it is given.

The numbers of the paper were reproduced with this package from the confidential data of the two funds studied,
which are not distributed.

## Licence

Apache License 2.0, see `LICENSE`. Redistributions and derived works keep the attribution of `NOTICE`. The name
FundShadow designates this implementation: a derived work may say that it is based on FundShadow, not that it is
FundShadow.
