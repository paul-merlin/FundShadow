# For AI agents and integrators

This page is for whoever connects the data of a real fund to FundShadow: a developer, or an AI assistant doing it on
their behalf. The toolbox is the tested reference of the method of the paper: call it, do not rewrite its formulas.
The work is in mapping the data to its inputs, and the rebuilt NAV tells whether the mapping is right.

## The pipeline

```python
from fundshadow import ShareClass, run_fund, decompose
from fundshadow.checks import check_inputs, reconcile, reconciliation_summary
from fundshadow.portfolio import build_strategy

# 1. map the data of the fund to the inputs below, then check them
issues = check_inputs(executions, prices, fx, currencies, 'EUR', dates, corporate, flows, classes)
# fix every 'error'; read every 'warning' and its 'fix'

# 2. the strategy (asset side) and the fund (liability side)
strategy = build_strategy(executions, prices, fx, currencies, 'EUR', dates, corporate)
history = run_fund(strategy, flows, classes, fx, 'EUR')

# 3. reconcile with the official NAV per share: the test of the mapping
table = reconcile(history, official_nav)          # DataFrame: dates x share classes, in the class currency
print(reconciliation_summary(table))               # largest gaps, and the dates where they enter

# 4. only then, the attribution
attribution = decompose(strategy.trades, strategy.closes, strategy.ratios)
```

Then, as needed: the attribution of one share (`share.share_fraction`, `share.transpose`), the cost of the flows
(`flows.split_flows`), the custody view, the liquidity, the leverage and the stress scenarios (see the
[conventions](conventions.md) and the [examples](examples.md)).

## The inputs

| Input | Form | Notes |
|---|---|---|
| `executions` | DataFrame: `timestamp`, `asset`, `quantity` (+ buy, - sell), `price` (gross, local currency); optionally `costs`, `settlement_currency`, `fx` | one row per execution, from the order management system or the broker confirmations |
| `prices` | DataFrame: dates x assets, close prices in local currency | **unadjusted** closes: a split halves the price on its ex-date |
| `fx` | DataFrame: dates x currencies, value of one unit in a common numeraire | the fund currency must be a column |
| `currencies` | dict: asset -> local currency | the fund currency by default |
| `dates` | valuation dates, sorted | normally the closes; `fund.valuation_dates` for weekly or monthly funds |
| `corporate` | DataFrame: `date` (ex-date), `asset`, and per share held `shares` (1), `dividend`, `withheld`, `paid` (0), `spinoff_asset`, `spinoff_shares`; optionally `ratio`, `payment_date` | see section 4 of the conventions for each event |
| `flows` | DataFrame: `timestamp`, `share_class`, `delta_shares` (+ subscription, - redemption); optionally `nav` | the launch subscriptions at the first date |
| `classes` | list of `ShareClass(name, currency, fee=..., initial_price=..., performance_fee=...)` | the management fee is an annual rate |
| `official_nav` | DataFrame: dates x share classes, NAV per share in the class currency | from the fund administrator |

Derivatives, bonds, cash accounts, financing contracts and target funds have their own modules, which turn their
data into executions, prices and corporate actions: `prepare_futures`, `prepare_options`, `prepare_swaps`,
`prepare_cds`, `prepare_forwards`, `prepare_financing`, the bond events.

## Pitfalls

* **Midnight.** A date without a time is midnight: a trade at 14:32 on a valuation date at midnight counts on the
  next valuation date. Normalize the trade timestamps, or give the valuation dates the time of the close.
* **Time zones.** Convert the timestamps to the local time of the valuation, then drop the time zone.
* **Adjusted prices.** Data vendors often give prices adjusted for splits and dividends: the corporate actions are
  then counted twice. Use unadjusted closes; `check_inputs` warns when an event does not match the move of the
  prices.
* **Signs.** A sale is a negative quantity, a redemption a negative number of shares, a charge a positive cost.
* **The cash of the fund** in its own currency is not an input: it is the numeraire. Other cash accounts are assets.
* **Target funds** are valued with a lag (`lags` of `build_strategy`) when the NAV used is the one of the day before.
* **Start from an inventory** (`run_fund(opening=...)`) rather than from the launch, when the history is long.

## Reading the reconciliation

The rebuilt NAV should match the official one to a few basis points; a gap is information, not noise:

* a gap that **appears at a date and stays** is an event missing or wrong at that date: a trade, a corporate action,
  a fee, a flow. `reconciliation_summary` lists the dates where the gap jumps most: look at the inputs of those dates
  first;
* a gap that **grows steadily** is a rate: a management fee, a charge not entered (`run_fund(charges=...)`), an
  interest;
* a gap on **one class only** is in its fees, its currency or its hedge.

Report the reconciliation with the results: an attribution is only as good as the NAV it explains.
