# Examples

The three examples run on invented data and print their results. Each checks an identity of the paper:
the change of NAV of one share equals the PnL of its share-portfolio minus its fees (Proposition 3).

```
python examples/walkthrough.py
python examples/bond_fund.py
python examples/fund_of_funds.py
```

## A European equity fund

`examples/walkthrough.py`, on the data written by `examples/make_data.py`: six stocks in euros, pounds and Swiss
francs, a dividend, a split, a euro class and a dollar class with a performance fee, and baskets traded at a spread
when investors subscribe or redeem. It runs every step: the strategy, its attribution, the share classes, the
share-portfolio, and the dilution caused by the flows.

```{literalinclude} ../examples/walkthrough.py
:language: python
:start-at: 'def main('
```

## A bond fund with futures and a hedged class

`examples/bond_fund.py`: government bonds, a corporate FRN, Bund futures given up to a clearing broker, and a
dollar class hedged by monthly FX forwards.

```{literalinclude} ../examples/bond_fund.py
:language: python
:start-at: 'def main('
```

## A fund of funds

`examples/fund_of_funds.py`: target funds valued at their NAV of the day before and traded at the NAV of the day,
so that the dilution has either sign.

```{literalinclude} ../examples/fund_of_funds.py
:language: python
:start-at: 'def main('
```
