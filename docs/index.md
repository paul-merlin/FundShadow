# FundShadow

FundShadow rebuilds the NAV of an open-ended fund from its transactions, as a shadow NAV does, and attributes its
performance down to the investor, including the cost of investor flows.

It is the companion code of *Who Pays for Investor Flows? Transaction-Based Attribution of Fund Performance at the
Investor Level* (P. Merlin, 2026), [SSRN 7743858](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7743858).

* [Conventions](conventions.md) explains how the fund is represented, and how each instrument is reduced to the
  same engine of trades, closes and events.
* [From the paper to the code](paper_map.md) gives, for each equation and proposition of the paper, the function
  that computes it.
* [Examples](examples.md) runs three invented funds end to end.
* [For AI agents and integrators](agents.md) gives the pipeline from the data of a real fund, the inputs, the
  pitfalls, and how to read the reconciliation with the official NAV.
* The [reference](api/index.rst) documents every module.

```
pip install -e ".[pricing]"      # QuantLib, for bonds, options, curves, swaps and CDS
```

```{toctree}
:hidden:
:maxdepth: 2

conventions
paper_map
examples
agents
api/index
```
