# Conventions

This page explains how FundShadow represents a fund, and how each instrument is reduced to the same engine. The
paper (see [paper_map](paper_map.md)) gives the model; the docstrings of each module give the details of its inputs.

## 1. One engine: trades, closes, events

Everything the package computes rests on one object, the strategy (`portfolio.Strategy`). It holds three things:

* **trades**: quantity and net price of each execution, in the fund currency, costs included;
* **closes**: the close price of each asset at each valuation date, in the fund currency;
* **events**: corporate actions, which rescale positions, distribute cash or redeem them.

The PnL of a strategy is its change of value, less what it paid for its purchases, plus what it received for its
sales (Eq. 3 of the paper). It splits exactly into execution PnL (each trade against the close) and holding PnL (the
positions held from one close to the next), over any partition of the trades and any sub-period.

The engine knows nothing about bonds, futures or swaps. Each module below only translates an instrument into trades,
closes and events. Once translated, every instrument gets the same attribution, the same share-portfolio and the
same flow split.

## 2. Dates, currencies, signs

**Dates**

* Valuation dates are the times at which the fund is valued, normally the close of each day.
* A trade, a flow, a transfer or a charge is counted at the first valuation date at or after its timestamp.
* pandas gives a date without a time the time midnight. If the valuation dates have no time, a trade at 14:32 on
  10 March falls after the valuation of 10 March and is counted on the next valuation date. To avoid this, either
  remove the time from the trade timestamps (`timestamp.dt.normalize()`), or give the valuation dates the time of
  the close (for example 17:30).
* An event (coupon, dividend, margin call) is booked at the close of its date, on the position held before the
  trades of that date.
* For a corporate action, that date is the **ex-date**, the first day the asset trades without the entitlement; it
  matches the market. The trades before the ex-date carry the entitlement, those of the ex-date do not (the
  contractual basis of the European market standards: the record date follows the ex-date by the settlement cycle
  minus one day, and from the move to T+1 in October 2027 both fall on the same day). The price falls at the
  opening of the ex-date, and the fund books the dividend receivable on that date.
* A split takes effect at the opening of its ex-date: the trades of the ex-date are in shares after the split.
  `attribution.holdings_at` gives the positions at any time, intraday included, on that basis.

**Currencies**

* Exchange rates (`fx`) give the value of one unit of each currency in a common numeraire, for instance euros per
  unit. The fund currency must be one of the columns.
* Prices are in the local currency of each asset (`currencies` maps each asset to its currency). An execution may be
  settled in another currency, with its exchange rate.
* A balance in a foreign currency is an asset priced at its exchange rate.

**Signs**

* A quantity is positive for a purchase, negative for a sale.
* A flow is a number of shares, positive for a subscription.
* A charge is positive for a cost.
* A transfer of cash moves a positive amount from a source to a destination.

## 3. The numeraire, and why derivatives are funded assets

The cash of the fund in its own currency is not an asset: it is the numeraire. Purchases are paid from it and sales
paid into it, without limit, and it bears no interest. Any other cash (a deposit at a broker, a margin account, a
balance in dollars) is an asset (section 5).

This choice handles derivatives without special cases. A derivative costs nothing, or little, to enter. FundShadow
holds it as an asset bought at its full price and funded by the numeraire. Since the numeraire bears no interest,
the funding costs nothing, and:

* the position net of its funding is worth exactly the value of the contract, so the PnL is exact;
* its PnL splits into execution and holding PnL like any other asset;
* the value of the asset is the notional exposure of the fund, which is what exposure and leverage limits measure.

Swaps and CDS use one more device. A unit of the asset is one unit of notional, priced at `1 + V / 100`, `V` being
the value of the contract per 100 of notional. The fictitious notional of 1 is bought at entry and redeemed at
maturity, which leaves only `V` in the PnL.

## 4. Events: one mechanism for dividends, coupons, defaults

Every event is a corporate action (`portfolio.corporate_trades`, Appendix B of the paper). It is given by what
the holder receives per unit held at the ex-date, in the currency of the asset:

* `shares`: units held after the event (1 by default, 0 when the position ends);
* `dividend`: gross cash distributed (0 by default);
* `withheld`: part of the dividend kept as tax (0 by default);
* `paid`: cash paid by the holder, the subscription price of a rights issue (0 by default);
* `spinoff_asset`, `spinoff_shares`: units of another asset received.

`build_strategy` derives the ratio of the paper, close before / close after, from these amounts and the close `P`
of the ex-date: `ratio = shares + (dividend - paid + spinoff_shares × P_spinoff) / P`, the spin-off converted into
the currency of the asset. The cash received is `dividend - withheld - paid`, so the tax withheld is a loss of the
holder at the ex-date. An optional `ratio` column replaces the derived value, for an event the prices do not
explain alone; a ratio equal to `shares` with cash distributed is refused, as it would drop the cash.

The engine turns the event into fictitious trades at the close, so that the PnL formulas hold unchanged. The
instruments use this one mechanism:

| Event | `shares` | `dividend` | other |
|---|---|---|---|
| Split 2-for-1 | 2 | 0 | |
| Cash dividend, coupon, premium, net swap coupon | 1 | `d` | `withheld` for the tax |
| Spin-off of 1 new share for 2 | 1 | 0 | `spinoff_asset`, `spinoff_shares = 0.5` |
| Rights issue, 1 new share for 4 at `K` | 1.25 | 0 | `paid = 0.25 K` |
| Redemption of a bond, swap or CDS at maturity; settlement of a single-name CDS after a credit event | 0 | the redemption value | |
| Default of one name of a CDS index (`m` names left) | `1 - 1/m` | `(1/m) × settlement price` | |

## 5. Instruments

Each row gives what the unit of the asset is, how it is priced, how it pays or ends, and what its value
represents. Distributions and redemptions are events (section 4). Expiries, exercises and the settlement of
forwards are closing trades at the final value, generated by the module.

| Instrument | Module | Unit | Price | Pays or ends by | Value of the position |
|---|---|---|---|---|---|
| Equity, fund, ETF | `portfolio` | one share | close (a target fund: its NAV, with a lag if needed) | corporate actions | market value |
| Fixed-rate bond, FRN | `bonds` | one unit of original nominal | dirty price / 100, times the nominal outstanding of an amortizing bond | coupons, partial redemptions, redemption at maturity or at the call | market value, accrued interest included |
| Inflation-linked bond | `bonds` | one unit of original nominal | real dirty price / 100 times the index ratio | indexed coupons, indexed redemption floored at par | market value, accrued interest included |
| Cash account (custodian, broker, margin, collateral) | `cash` | one unit of currency at the start | accumulation index of its rate; falls to the recovery if the counterparty defaults | transfers (interest is in the price) | balance |
| Repo, reverse repo, cash collateral of a loan of securities | `financing` | one unit of currency at the start | accumulation index of the repo or rebate rate | closing trade at the end (interest is in the price) | the debt (negative) or the claim; the securities given or lent stay among the positions |
| Future | `futures` | one contract | quoted price × multiplier | closing trade at expiry | notional exposure |
| FX forward | `forwards` | one unit of a currency at maturity (two legs) | discount factor of the leg | closing trades at maturity, net or physical | the two legs: exposure by currency |
| Option | `options` | one contract | premium × multiplier | closing trade at exercise or assignment, delivery of the underlying | market value (`delta_exposure` for the exposure) |
| Interest rate swap | `swaps` | one unit of notional | `1 + V / 100` | net coupons, maturity | notional |
| CDS, single-name or index | `credit` | one unit of notional | `1 + V / 100`, accrued premium included | premiums, credit events, maturity | notional: the exposure to the reference entities |

**Cash movements of derivatives.** Futures margins are transfers between the fund and its margin account at the
clearing broker (`futures.prepare_futures`), paid the next business day by default. The account holds the initial
margin and the gains left in it. A loss is taken from these gains first; the rest is called and paid by the fund
from its own cash, so the account never falls below the initial margin. Between the call and the payment, the
amount due is a claim on the broker, or a debt to it, and `cash.exposures` counts it in the exposure to that
broker. Cash
collateral posted under an OTC agreement is entered as transfers (`cash.transfer_executions`).

**Hedged share classes.** The currency hedge of a class is a strategy of its own, passed to `run_fund(overlays=...)`.
Its PnL is borne by that class only, the rest of the fund being shared in proportion to the value of the classes.
`forwards.hedge_ratio` measures the hedge ratio, and `share.overlay_fraction` gives the share of the overlay held by
one share.

## 6. Prices: supplied first, computed if needed

For every instrument, prices supplied by the user take priority: the settlement prices of the exchange, the values
of the counterparty or the fund administrator. The models fill in only the dates without a price. The attribution
then reconciles with the official NAV, and the models never contradict the books.

The models run on QuantLib (`pip install fundshadow[pricing]`):

| Instrument | Model |
|---|---|
| Bonds | schedules, day counts, yield to price conversion |
| Options | Black-76 (on futures), Black-Scholes-Merton (on stocks and indices); finite differences for American options and discrete dividends |
| Interest rate curves | bootstrapped every day from overnight swaps (ESTR, SOFR, SONIA) and from deposits and swaps (Euribor), dual curve (`curves.bootstrap`), or supplied as zero rates (`curves.ZeroCurve`) |
| Swaps | remaining net coupons, discounted; the floating coupons not fixed yet projected on the projection curve |
| CDS | ISDA standard model, a flat hazard rate implied from the quoted spread; indices quoted in price (CDX High Yield) valued from their price |

The models can also check the prices supplied: called without them (`swaps.swap_prices`, `credit.cds_prices`,
`options.option_prices`), they give the model price at every date, to compare with the values of the counterparty
or the administrator. Bonds are priced from a yield only, not from a curve.

## 7. Liability side

**Share classes**

A share class (`fund.ShareClass`) is defined by its currency, its initial price and its fees: a management fee
and, optionally, a performance fee.

**Fees**

The fees computed by the toolbox:

* the **management fee**, an annual rate charged on the assets of the class, compounded over the calendar days
  between two valuation dates;
* the **performance fee** (`fees.PerformanceFee`), provisioned at each valuation date and crystallised at the end of
  the financial year, following the AFG-AFTI guide. Three methods: `'indexed'` (fictitious fund, the method the
  guide recommends), `'reference_nav'` (NAV of reference) and `'hwm'` (high-water mark). The reference can be an
  index, a hurdle rate, or both. Options: catch-up of past underperformance over five years, fee only when the
  return of the year is positive, cap, and redemptions counted gross or net;
* **equalisation** (`equalisation`), for the method `'hwm'` with `PerformanceFee(equalisation=True)`: subscriptions
  pay the NAV before the provision, and `equalise` follows each subscription as a lot, with its credit or its debit.
  The flows it returns (credits converted into shares, debits paid by redeeming shares) are added to the flows of
  `run_fund`; they leave the NAV per share unchanged.

Charges that are not modelled (custody, administration, audit, rebates, interest, or fees actually provisioned when
they differ from the model) are entered by hand with `run_fund(charges=...)`, by date and share class.

**Flows**

Flows are numbers of shares by class. They are executed at the rebuilt NAV, or at the official NAV when it is given
(`flows['nav']`).

**Starting from an inventory**

Rebuilding a fund from its launch needs every input since then. The fund can start instead from an inventory
(`inventory`), typically the last audited one, at the end of the financial year, when the performance fee is
crystallised: its positions, and for each class its number of shares, its NAV and the state of its performance fee
(provision, high-water mark or reference NAV and its date, underperformances to catch up). The positions are
opened at their inventory price, so they bring no execution PnL, and the cash in the fund currency is the net assets
less the positions. Only the executions, flows, charges and corporate actions after the inventory date are needed.

`inventory_at` gives the inventory computed by the toolbox at any valuation date, to reconcile it with the audited
one. Restarting from it gives the same results after that date as the whole history (checked to `1e-13` on the
fund of the paper).

**Flow split: conviction versus flow-driven trades**

`flows.split_flows` splits the strategy into the trades decided by the manager (conviction) and the trades that
invest subscriptions or pay redemptions (flow-driven). It needs the time between the announcement of the flows and
the centralisation (`window`, 5 hours by default). Trades in that window may absorb the flows; trades outside it
are conviction trades. The window never goes back beyond the previous valuation date: a trade valued at an earlier
date is marked to its own close, so it is a conviction trade, and the flow-driven strategy is empty at every close
(its loss, the dilution, is a pure execution PnL). A fund valued every day thus has windows shorter than a day; a
fund valued weekly may set `window` to several days to capture the trades of the week.

## 8. Three views: administrator, custodian, orders

The strategy and the NAV are the view of the **fund administrator**: trades at their trade date, which values the
fund. Two other views follow the same fund at other moments of the life of a trade.

**Custodian** (`custody`). Each execution has two legs, the securities and the cash, which move at their settlement
date: expected (the trade date plus the cycle of the market, `custody.SETTLEMENT_CYCLES`: T+1 in the United States,
T+2 in Europe, the United Kingdom and Switzerland until 11 October 2027, then T+1), and actual, from the custody
statements. `custody_view` gives at each valuation date:

* the trades pending settlement, by counterparty, and those past their expected date (failed settlements);
* the settled positions and the settled cash by currency (the cash of the administrator less the cash not settled
  yet, subscriptions and redemptions included), and the cash expected at each future date (`ladder`);
* the settlement exposure to each counterparty: under delivery versus payment (DVP), the cost of replacing the
  trade at the current price, `max(q (P - p), 0)`; when the fund gave its leg without receiving the other one (a
  free delivery, a payment without delivery: FX outside CLS, some target funds), the whole amount due.

Without custody statements, the view is a projection: every leg settles at its expected date.

`csdr_penalties` gives the cash penalties of the failed settlements under CSDR, in the markets of the EU and the
EEA: every business day of a fail, the party that fails pays the other a rate of the value of the securities (1 bp
for a liquid share, 0.1 bp for sovereign debt...: `CSDR_RATES`, Delegated Regulation 2017/389) or, for a lack of
cash, the overnight lending rate of the central bank on the cash. `market_claims` lists the distributions paid to
the wrong party because a trade did not settle by the record date: the seller of a purchase failed over the record
date owes the fund its dividend, and the fund owes the buyer the dividend of a sale it did not deliver.

An asset can have its own cycle, before the cycle of its market, and a purchase and a sale can settle differently,
for instance `{**SETTLEMENT_CYCLES, 'FUND_X': {'buy': 2, 'sell': 4}}`. The subscriptions and redemptions of the
fund itself can also have two cycles (`flow_cycle={'subscription': 2, 'redemption': 3}`).

The cash of a corporate action given with a payment date (`payment_date`) is a receivable from the ex-date to the
payment date: in the NAV, not in the settled cash, and in the cash expected (`receivables`, `ladder`). A dividend in a
currency the fund has no account in stays in that currency until the payment date, and is converted at the rate of
that date, as the custodian does: the exchange PnL of the receivable is in the NAV.

**Orders** (`orders`). The orders placed and not executed yet change what the fund will hold if the market moves: a
stop-loss sells a falling position, a buy limit order buys more of it. `open_orders` gives them at any time, with the
quantity not executed yet; `stress_with_orders` applies a price shock with the orders it triggers. A gradual move
executes them at their price; a gap executes the stops at the shocked price, and a stop-limit not at all when the
price jumps beyond its limit. Only the orders resting in the order book of the exchange are executed by default: a
stop kept by the broker, or not sent, is reported but not counted as a protection.

## 9. Liquidity

What the fund can sell, and when it is paid: the target funds at the terms of their prospectus, the listed assets at
a share of their volume. Both give cash by date, which `liquidity.combine` adds up.

**Target funds** (`target_funds`). A target fund is not sold on a market: an order is dealt at one of its NAV dates,
if it reaches the fund before the cut-off less the notice period, and paid a number of business days after that NAV
date. `FundTerms` holds the terms of the prospectus: the NAV dates (daily, weekly, monthly, quarterly, or a list),
the cut-off (business days before the NAV date and time), the notices and the settlement cycles of subscriptions
and redemptions, and what can hold a redemption back:

* a **gate** lets out at most a fraction of the fund (shared pro rata between the requests of all its investors) or
  of the holding of the investor at each NAV date; the rest is carried to the next NAV date, or cancelled and sent
  again with its notice;
* a **lock-up** forbids the redemption for a period after the subscription (hard), or charges a fee (soft). It
  runs lot by lot: `lots` gives the lots held from the executions (each subscription opens a lot, each redemption
  takes the oldest first, or the newest with `lot_order='lifo'`), or from the register of the target fund at an
  inventory;
* a **redemption fee** is kept by the target fund;
* a **suspension** removes the NAV dates of a period: the orders wait for its end;
* a **side pocket** sets apart a fraction of the target fund: a redemption pays the rest at once, and the side
  pocket at its release, at a date often unknown.

`order_dates` gives the NAV date and the settlement date of an order sent now; `redemption_schedule` the
redemptions of an order, with the requests of the other investors in a run; `redemption_ladder` the cash the target
funds of the portfolio pay back, by date, net of the fees, the side pockets without a release date apart. A stress
on the terms themselves (a gate triggered, a suspension) changes them with `dataclasses.replace`. `settlement_cycles`
gives their cycles to the custody view: the executions of a target fund are dated at their NAV date, and a
redemption fee is a cost of the execution.

**Liquidity of the assets** (`liquidity`). A position is sold at most a fraction of its average daily volume a day
(`participation`, 20% by default), the volume scaled down in a stress (`stress`). The volume is an input: the
addressable volume (the lit venues, the auctions and the dark pools) is the right one; the main market alone
understates the liquidity of a European share, the volume with every trade reported OTC overstates it. The same
definition for every fund matters more than its precision: it makes the results comparable.
`liquidation_schedule` gives the cash freed day by day, each position at its own pace or all of them pro rata;
`liquidity_profile` sorts it into the buckets of days of the AIFMD reporting (1, 2-7, 8-30, 31-90, 91-180, 181-365,
more than 365 days); `combine` adds the cash paid back by the target funds. `observed_participation` measures, from
the executions of the fund, the share of the volume it actually took, to calibrate the participation.

## 10. Leverage

The leverage is the exposure of the fund divided by its NAV (`leverage`). The exposure of a position is its
equivalent position in the underlying (Delegated Regulation 231/2013, Annex II), in the fund currency. Most of it
is already the value of the position in the toolbox, which holds the derivatives at their notional (section 3):
the value of a future is its notional; a swap and a CDS are held at their notional; a forward is two legs, of which
the leg in a foreign currency is the exposure. The options are converted with their delta
(`options.delta_exposure`), supplied to `exposures`.

A swap counts positive when the fund receives the fixed rate (`swap_signs`); a CDS sold, for the higher of its
notional and the market value of its reference asset (`reference_values`); the reinvestment of cash collateral and
the reuse of collateral under repurchase agreements and securities lending count (Annex I): the cash borrowed in
a repo, or received as collateral, is in the fund, and what it buys is among the positions; the debts and claims of
the contracts (`financing`) are cash, a debt counting nothing in the commitment; the collateral received in
securities and reused adds its market value (`financing.reused_collateral`, passed as `financing` to `exposures`).
`financing` also gives the exposure to each counterparty of the contracts and the cash due at their end, an open
contract being due the next business day.

* **Gross** (AIFMD, Article 7): the absolute exposures added up, the cash in the fund currency excluded.
* **Commitment** (AIFMD, Article 8): the exposures netted by underlying and by hedging set, then added up in
  absolute value. The hedging sets are designated by the manager (`hedge`): a future on an index against the basket
  of its shares, for instance. The cash in the fund currency is counted, the text not excluding it, when positive:
  an overdraft is a borrowing already reinvested in the positions.
* **UCITS commitment** (CESR/10-788): the derivatives only, after netting and hedging, plus the reinvestment of
  collateral, at most 100% of the NAV.

The interest rate derivatives outside the hedging sets can be netted by duration (`target_duration`, Annex III):
converted into bonds of the target duration of the fund, allocated by maturity to the buckets 0-2, 2-7, 7-15 and
over 15 years, netted fully within a bucket, and between buckets with the amount netted counting for 40%, 75% or
100% as the buckets are adjoining, one apart or the most remote.

The hedging sets and the exemptions are claimed by the manager. `check_hedges` tests what the data can test of the
criteria of a hedge: the same asset class, a reduction of the risk, and in the worst days of the hedged positions
(the positions of the date applied to the past price changes). `check_exemptions` checks that the derivatives
exempted as combined with cash are covered by cash.

## 11. Stress scenarios

A scenario (`stress.Scenario`) shocks the prices (by asset, by asset class, one shock for the rest), the exchange
rates and the volumes, and asks for redemptions, a fraction of the NAV after the shock. It can also bring a run on
the target funds or change their terms (a gate, a suspension). `run_stress` applies it to the fund at a date
(`FundState`) with the modules of the previous sections:

* the PnL, with the open orders the shock triggers, the stops kept by a broker reported but not executed;
* the calls the shock brings: the variation margin of the futures and the rise of their initial margins (the
  excess of the margin accounts paying first); the collateral of the OTC derivatives under the agreement of each
  counterparty (`CollateralAgreement`: threshold, minimum transfer, lag); the margin calls of the repos and of the
  cash collateral of securities lending when their securities fall or the haircut rises. The options bought pay
  nothing until they are sold;
* the cash available to pay the redemptions, date by date: the cash of the fund and of the stops executed, the
  calls, the currency balances, the listed assets sold at a
  share of their stressed volume, the target funds at their terms, the end of the financing contracts;
* the tools of the fund (`FundTools`), which a scenario can change: swing pricing (the redeeming investors paid at
  a NAV lowered by the swing factor above a threshold of redemptions, the difference staying in the fund),
  redemptions in kind (a share paid with a slice of the securities and target funds), a gate (at most a fraction of
  the NAV paid per dealing date, the rest carried to the next business days);
* the coverage of the redemptions at each payment date: the cash available over the cash paid so far, the
  shortfall, the first date the cash covers them, and the largest redemption the fund can pay at the first date;
* the leverage after the shock.

`historical_shocks` gives the shocks of a past period from the prices (March 2020, for instance).

## 12. Known limits

**Liability side**
* Equalisation: whole lots only (a partial redemption of a lot is not followed), and the credits are
  invested with the fund, as part of its provision.
* Inventory: the excess of a margin account over the initial margin is not part of it (the futures module starts
  its tracking again from the inventory date); nor is a currency account with a zero balance, so the cash of a
  corporate action in that currency is converted into the fund currency unless `corporate_cash='local'`; the
  equalisation lots start again at the inventory date, which is exact at a crystallisation.

**Bonds**
* Called bonds are redeemed at the call exercised; their prices before are supplied (no option-adjusted model).
* Ex-coupon periods for fixed-rate and inflation-linked bonds, not for FRNs.
* Inflation-linked bonds index their coupon at its payment date and are not amortized; the valuation accrual
  (`accrual='valuation'`) applies to bonds quoted on their original nominal only.

**Derivatives**
* Collateral calls under an OTC agreement are not computed; enter them as cash transfers.
* CDS: a single spread per date (no spread curve); the accrued premium at default is paid at the settlement, not at
  the next coupon date; no tranches and no index options.
* The ISDA model of the CDS uses the discount curve supplied, not the ISDA standard curve.

**Corporate actions and cash**
* Without a payment date, the cash of a dividend or a coupon is received at the ex-date: the PnL is the same, but
  the cash is available one or two weeks too early, and a dividend converted into the fund currency is converted at
  the rate of the ex-date. Give `payment_date` for the cash to be a receivable until it is paid.
* The record date is not needed for the NAV: the trades before the ex-date carry the entitlement, even if they
  settle after the record date. The custody view shows the cash at the payment date; the claims that move it from
  the wrong party (`custody.market_claims`) are listed apart, not dated at their own payment.
* In the United States, the ex-date of a distribution of 25% or more of the value of the security (a split, for
  instance) is the business day after the payment date (FINRA Rule 11140): the custodian shows the new shares a
  day or two before the price falls. The positions of the toolbox then differ from the custody statements over those
  days; the valuation is right.
* The strategy and the NAV move the cash at the trade date (trade-date accounting, as the NAV); the custody view
  (section 8) follows the settlement dates of the executions, of the flows, and of the corporate actions given
  with a payment date; the charges are settled at their date.

**Target funds**
* The shares of a target fund and the requests of its other investors are held constant over the redemption; the
  cash is valued at the last NAV, not at the NAV of the dealing date.
* The side pocket is a fraction of the shares redeemed, valued at the last NAV; its value at the release is
  unknown.
* Not modelled: the holdback of a part of the redemption until the audit of the target fund.

**Liquidity**
* One volume and one participation by asset, constant over the liquidation; the cost of a sale is a fraction of its
  value, not a function of its size; the price does not move while the fund sells.
* Bonds, derivatives and assets without a volume are left out; the cash freed is dated at the sale, not at its
  settlement.

**Leverage**
* The cash borrowed and held, not reinvested, counts in the commitment as the rest of the cash, while Annex I
  counts no exposure for it: the cash of the fund is one amount, which part of it was borrowed is not known.
* The lending fee of securities lending is entered with the charges; the haircuts and the margin calls of the
  contracts are not modelled.
* The hedges: the criteria (a), no aim of return, and (c), the specific risks offset too (not a share hedged by a
  derivative on another share), are left to judgement; the exemptions of Article 8(4) (a swap of the performance of
  assets held) are not checked.

**Stress scenarios**
* The shock is instantaneous, one change per asset: the prices do not move further while the fund sells, the
  redemptions come in one wave, and the volume is cut by one factor.
* The initial margin of the OTC derivatives (uncleared margin rules) and of the options written is not stressed;
  the collateral received is counted as cash, the collateral posted in securities is not distinguished. The
  exposures of the options move with their underlying, their delta unchanged.
* The swing factor is given, not computed from the costs of the sales; the slice paid in kind is taken at once,
  for all the dealing dates; the gate is a fraction of the NAV after the shock, held constant.

**Custody and orders**
* Custody: a split between the trade and its settlement is not applied to the quantity still pending; the
  settlement cycles are by market, to be overridden by asset for bonds, funds and other instruments; the shares
  delivered by a corporate action (scrip, spin-off) are settled at the ex-date, only the cash waits for the payment
  date; a payment is never late (no actual payment date); the receivables pending at the date of an inventory are
  not part of it.
* CSDR: the penalties are given by day of fail, not at their monthly payment by the depository, and the fails not
  attributable to the participants (excluded since 17 January 2026) are to be left out by the user; the value of
  the securities is the close of the day in the fund currency, not the reference price published by the depository.
  The market claims are listed, not added to the cash of the custody view.
* Orders: one price shock per asset, without market impact or partial executions; a stop executes on the path from
  the price before the shock to the shocked price, either gradual or a gap.

## 13. Possible improvements

* **CSDR**: the penalty rates proposed by ESMA in October 2025, when they are adopted (`rates`).
* **Target funds**: holdbacks.