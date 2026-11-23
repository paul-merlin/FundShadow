# fundattrib

Transaction-based performance attribution of open-ended funds, from the fund to the investor, with the cost of
investor flows.

Companion code of *Who Pays for Investor Flows? Transaction-Based Attribution of Fund Performance at the Investor
Level* (P. Merlin, 2026). Work in progress.

* `portfolio`: the investment strategy of the fund from its executions in local currency (settlement legs in foreign
  currencies, corporate actions booked as fictitious trades, price lags of target funds).
* `attribution`: exact decomposition of the PnL of any sub-strategy into execution and holding PnL (static and
  timing), additive over any partition of the trades and over sub-periods.
* `fund`: share classes, fees, centralisations and NAV, valued daily, weekly or monthly.
* `fees`: performance fees (indexed asset, reference NAV or high-water mark, five-year catch-up of
  underperformance), following the AFG-AFTI guide and the ESMA guidelines.
* `share`: the share-portfolio, which carries the attribution over to the return of an investor without linking.
* `flows`: trades driven by investor flows (perfect basket), dilution and implied swing factor.

```
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[test]"
.venv/Scripts/python -m pytest
```
