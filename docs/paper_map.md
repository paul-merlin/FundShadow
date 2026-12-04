# From the paper to the code

This page maps each element of *Who Pays for Investor Flows? Transaction-Based Attribution of Fund Performance at the
Investor Level* (P. Merlin, 2026) to the function that computes it. Equation and section numbers are those of the
paper. `examples/walkthrough.py` runs every step below, in this order, on an invented fund.

## Section 2: a transaction-based model of the fund

| Paper | Code |
|---|---|
| Executions `(q, p)` at net prices, costs included | `portfolio.build_strategy`, which returns a `Strategy` (`trades`, `closes`, `ratios`) |
| Foreign currencies are assets: a position in a currency, priced at its exchange rate | the purchase or sale of a security settled in a foreign currency moves that position automatically (a trade of the currency at the close rate, column `fx_leg`); spot FX trades are entered as executions of the currency (`asset='USD'`, `price` = the rate in the fund currency) |
| Valuation periods `I_j = (t_{j-1}, t_j]`: an execution belongs to the first valuation date at or after it | every module; `fund.valuation_dates` for weekly or monthly valuations |
| Position `ω_{i,j}` of asset `i` at the close of valuation date `t_j` (Eq. 1) | `attribution.holdings`: one row per valuation date `j`, one column per asset `i`, after the trades of the date, in current units (adjusted for splits) |
| Position at any time `u`, intraday included (footnote of Eq. 1) | `attribution.holdings_at(trades, closes, timestamps, ratios)` |
| Value `V_j(S)` (Eq. 2) and PnL `PnL_{a,b}(S)` (Eq. 3) | `attribution.decompose(...).total['pnl_total']`, `decompose_timeseries` by period |
| Cash in the fund currency: the unit of account (numeraire); it earns no interest | Nothing to enter: the fund currency has no price and no position. Purchases are paid from it and sales paid into it. Cash that earns interest, or is held at a broker or a clearing house, is a cash account (`cash.CashAccount`): an asset whose price is an index that accrues its interest (see [conventions](conventions.md), section 3) |
| Ownership `o_{c,j}` (Eq. 4), NAV (Eq. 5), centralisation (Eq. 6) | `fund.run_fund`, which returns a `FundHistory`: columns `ownership`, `nav`, `shares`, `value` |
| Provisions `τ_{c,j}`: management fees, class-specific PnL | `ShareClass(fee=...)`; `run_fund(charges=...)` for charges observed; `run_fund(overlays=...)` for a currency hedge borne by one class |
| Performance fee of the fund of funds (Section 4.2), provisioned with the gain of the fund over 2019 | an observed charge, `run_fund(charges=...)`; `fees.PerformanceFee`, through `ShareClass(performance_fee=...)`, models a performance fee from its rules instead |
| Launch of a class at its initial price | `ShareClass(initial_price=...)`; or a start from an inventory instead of the launch: `run_fund(opening=...)` (`inventory` module) |

## Section 3: decomposing the PnL

| Paper | Code |
|---|---|
| Sub-strategies and partitions; additivity (Proposition 1, Eq. 7) | `Strategy.subset(mask)`; `attribution.aggregate(decomposition, groups)` for a partition by asset (sector, country...) |
| Execution and holding PnL (Proposition 2, Eq. 8) | `decompose(...)`: columns `pnl_execution` and `pnl_holding` |
| Share-portfolio: fraction `o^σ_j = o_{c,j} / N_{c,j}` (Eq. 9) | `share.share_fraction(history, share_class)` |
| Transposition of a strategy, basket trades at the close | `share.transpose(strategy, fraction)`: the basket trades are flagged in the column `basket` |
| Exact attribution of a share return (Proposition 3, Corollary 1) | `decompose(transpose(...))` gives the PnL; `share.share_fees` gives the fees charged to the share; the change of NAV is the PnL minus the fees (checked in `examples/walkthrough.py`, step 4) |
| A share of a hedged class | `share.overlay_fraction`: the share also holds `1 / N_{c,j}` of the overlay of its class |
| Leverage before a centralisation `λ_j` (Eq. 10) | not a function: `aum / (aum - flow)` from `FundHistory.centralisations()` |
| Perfect basket (Eq. 11) and allocation to the executions (Eq. 12) | `flows.flow_driven_trades(trades, closes, centralisations, window=...)` |
| Partition into flow-driven and conviction strategies | `flows.split_flows(strategy, centralisations, window)`, which returns a `FlowSplit` |
| Centralisations: net flows and assets after centralisation | `FundHistory.centralisations()` (the common assets, net of the overlays) |
| Dilution `D_j` (Definition 1) | `FlowSplit.dilution()`, by centralisation |
| Implied swing factor `s` | `dilution().sum() / centralisations['flow'].iloc[1:].abs().sum()` (the launch excluded) |

## Section 4: empirical application

| Paper | Code |
|---|---|
| Reconstruction of the NAV and comparison with the official NAV | `run_fund` with the official NAV in `flows['nav']`: orders are then executed at the official price |
| Fees paid monthly, provisioned over the month they cover | `run_fund(charges=...)` |
| Target funds valued at the NAV of the day before (fund of funds) | `portfolio.lagged_prices`, through `build_strategy(lags=...)`; their corporate actions are moved by the same lag |
| ETF dividends, splits | `build_strategy(corporate=...)` |
| Contributions by sector or asset category, fund view and share view | `aggregate(decompose(...), groups)` on the fund strategy and on its transposition |
| Tables 1 to 5 | computed from the confidential data of the two funds, not distributed |

## Appendix B: corporate actions

| Paper | Code |
|---|---|
| Ratio, shares obtained, cash distributed; fictitious trades at the close of the ex-date | `portfolio.corporate_trades`, applied by `build_strategy(corporate=...)`, which derives the ratio from what the holder receives per share (`shares`, `dividend`, `withheld`, `paid`, `spinoff_asset`, `spinoff_shares`); see section 4 of the conventions |
| Splits and free shares | `shares` only: a rescaling, without trade |
| Cash dividends, value withheld | `dividend`, `withheld`: a sale at the close, or below the close for the tax withheld |
| Rights issues, spin-offs | `paid`; `spinoff_asset`, `spinoff_shares` |

## Beyond the paper

The package goes further than the paper in two directions.

* **The holding PnL is split into static and timing PnL.** `decompose` gives `pnl_static`, the PnL of the average
  allocation over the period, and `pnl_timing`, the covariance between the positions and the subsequent price moves.
  `attribution.timing_test` tests the significance of the timing PnL against random timings. Unlike execution and
  holding PnL, these two components are not additive over sub-periods.
* **Other instruments are handled.** The paper uses equities, funds and ETFs. The package also handles bonds, cash
  accounts, futures, FX forwards, hedged classes, options, swaps and CDS, all on the same engine. The
  [conventions](conventions.md) page explains how.
