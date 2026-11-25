"""Leverage of the fund: the gross and commitment methods of the AIFMD, the commitment approach of the UCITS rules.

The leverage is the ratio of the exposure of the fund to its NAV (Delegated Regulation (EU) 231/2013, Article 6). The
exposure of a position is its equivalent position in the underlying asset (Annex II), in the fund currency, signed:

* a security, a currency balance: its market value;
* a future: the number of contracts times the multiplier times the price, the value the toolbox already gives it
  (a bond future: the price of the cheapest-to-deliver bond, an interest rate future: its notional, supplied);
* an interest rate swap: its notional, positive when the fund receives the fixed rate (``signs``, :func:`swap_signs`);
* a CDS: protection sold, the higher of its notional and the market value of the reference asset
  (``reference_values``, at par without it); protection bought, minus the market value of the reference asset;
* an FX forward: the notional of its leg in a foreign currency at the spot rate; its leg in the fund currency is
  not an exposure;
* an option: its delta-equivalent exposure, supplied (:func:`fundshadow.options.delta_exposure`);
* the reinvestment of cash collateral and the reuse of collateral received under repurchase agreements and
  securities lending (Annex I; CESR/10-788, Box 9): with the contracts in :mod:`fundshadow.financing`, the cash
  borrowed is reinvested among the positions and only the collateral reused is added
  (:func:`fundshadow.financing.reused_collateral`, as ``financing``); without them, the amount reinvested outside
  the positions, as ``financing``, not to count it twice.

Three measures:

* **gross** (AIFMD, Article 7): the sum of the absolute exposures, the cash and cash equivalents in the fund currency
  excluded;
* **commitment** (AIFMD, Article 8): the sum of the absolute exposures after netting (the positions on the same
  underlying offset each other) and hedging (the positions of a hedging set designated by the manager, an index
  future against a basket of shares for instance, offset each other). The cash in the fund currency counts as a
  position, the text not excluding it (``commitment_cash=False`` to leave it out), but only when positive: an
  overdraft is a borrowing whose reinvestment is already among the positions. A derivative exempted by Article 8(4)
  or 8(5) (a swap of the performance of assets held, a derivative combined with cash equivalent to holding the
  asset) is left out;
* **UCITS commitment** (CESR/10-788): the commitment of the derivatives only, after netting and hedging with them
  and with the securities, plus the reinvestment of collateral, at most 100% of the NAV.

The interest rate derivatives outside the hedging sets can be netted by duration (``target_duration``; AIFMD
Article 11 and Annex III, CESR/10-788 Box 7): each is converted into a position in a bond of the target duration of
the fund, ``exposure x duration / target duration``, allocated by maturity to the buckets 0-2, 2-7, 7-15 and over 15
years, and netted: fully within a bucket, then between buckets, the amount netted counting for 40% between two
adjoining buckets, 75% between buckets one apart, 100% between the two most remote; the rest counts in full.

:func:`exposures` builds the table of exposures at a valuation date from the strategy; :func:`leverage` gives the
three measures; :func:`leverage_history` follows them date by date. The hedging sets and the exemptions are claimed
by the manager: :func:`check_hedges` tests the criteria of a hedge that the data can test (same asset class, a
reduction of risk, in normal and in stressed markets), :func:`check_exemptions` that the derivatives exempted under
Article 8(5) are covered by cash.
"""
import numpy as np
import pandas as pd

from fundshadow.attribution import holdings

KINDS = ('security', 'currency', 'cash', 'future', 'swap', 'cds_sold', 'cds_bought', 'forward_leg', 'option',
         'derivative', 'financing')
DERIVATIVES = ('future', 'swap', 'cds_sold', 'cds_bought', 'forward_leg', 'option', 'derivative')
#: kinds held in the toolbox at their notional, funded by the cash of the fund: their market value is not their value
NOTIONAL = ('swap', 'cds_sold', 'cds_bought')
BASE_CASH = 'cash in the fund currency'
#: upper bounds of the maturity buckets of the duration netting, in years
MATURITY_BUCKETS = (2.0, 7.0, 15.0)
#: weight of the amount netted between buckets 1, 2 and 3 apart
DURATION_WEIGHTS = (0.4, 0.75, 1.0)
COLUMNS = ['kind', 'market_value', 'exposure', 'underlying', 'hedge', 'exempt', 'duration', 'maturity']


def _rate(asset, currencies, fx_row, fund_currency):
    currency = (currencies or {}).get(asset, fund_currency)
    if fx_row is None:
        if currency != fund_currency:
            raise ValueError('The exchange rates are needed for the notional of {}'.format(asset))
        return 1.0, currency
    return float(fx_row[currency] / fx_row[fund_currency]), currency


def swap_signs(swaps):
    """Sign of the exposure of each interest rate swap: +1 when the fund receives the fixed rate, -1 when it pays it.

    :param swaps: :class:`fundshadow.swaps.InterestRateSwap` objects
    """
    return {swap.asset: 1.0 if swap.receive == 'fixed' else -1.0 for swap in swaps}


def exposures(strategy, date, kinds=None, fund_currency=None, currencies=None, fx=None, nav=None, overrides=None,
              underlying=None, hedge=None, exempt=(), signs=None, reference_values=None, durations=None,
              maturities=None, financing=None):
    """Exposure of each position at a valuation date, as the leverage rules convert it.

    :param kinds: mapping from asset to its kind (``KINDS``), ``'security'`` by default; a currency held (a column of
        ``fx``) is a ``'currency'``, the cash accounts in the fund currency are ``'cash'``
    :param currencies: local currency by asset, and ``fx`` the exchange rates (as for
        :func:`fundshadow.portfolio.build_strategy`), for the notionals of the swaps, CDS and forward legs
    :param nav: net assets of the fund at ``date``: adds the cash in the fund currency, NAV less the market values
    :param overrides: exposure by asset in the fund currency, replacing the one computed: the delta-equivalent
        exposure of the options, the notional of an interest rate future (a Series, or a DataFrame by date)
    :param underlying: mapping from asset to the key on which the positions are netted, the asset itself by default
        (the currency for a forward leg); an option on a share nets with the share
    :param hedge: mapping from asset to its hedging set
    :param exempt: derivatives exempted from the commitment (Article 8(4) and 8(5))
    :param signs: mapping from asset to the sign of its exposure, for the swaps (:func:`swap_signs`)
    :param reference_values: mapping from CDS to the market value of its reference asset per unit of notional (the
        price of the reference bond divided by 100), a Series or a DataFrame by date
    :param durations: mapping from interest rate derivative to its duration in years, for the duration netting
    :param maturities: mapping from interest rate derivative to its residual maturity in years (the bucket), its
        duration by default
    :param financing: exposure of the reinvested cash collateral and of the reused collateral not among the positions,
        by name (Series): repurchase agreements, securities lending
    :return: DataFrame by position with ``kind``, ``market_value``, ``exposure``, ``underlying``, ``hedge``,
        ``exempt``, ``duration`` and ``maturity``
    """
    date = pd.Timestamp(date)
    kinds = dict(kinds or {})
    held = holdings(strategy.trades, strategy.closes, strategy.ratios).loc[date]
    held = held[held != 0]
    closes = strategy.closes.loc[date, held.index]
    fx_row = None
    if fx is not None:
        fx_row = fx.reindex(fx.index.union([date])).ffill().loc[date]
    if isinstance(overrides, pd.DataFrame):
        overrides = overrides.loc[date]
    if isinstance(reference_values, pd.DataFrame):
        reference_values = reference_values.loc[date]
    reference_values = {} if reference_values is None else dict(reference_values)
    durations, maturities = dict(durations or {}), dict(maturities or {})
    rows = []
    for asset, quantity in held.items():
        value = float(quantity * closes[asset])
        kind = kinds.get(asset, 'currency' if fx is not None and asset in fx.columns else 'security')
        if kind not in KINDS or kind == 'financing':
            raise ValueError('Unknown kind {} for {}'.format(kind, asset))
        key = (underlying or {}).get(asset, asset)
        market_value, exposure = value, value
        if kind in NOTIONAL or kind == 'forward_leg':
            rate, currency = _rate(asset, currencies, fx_row, fund_currency)
            notional = float(quantity) * rate
            if kind in NOTIONAL:
                market_value = value - notional  # the value of the contract, its notional being funded
                reference = reference_values.get(asset)
                if kind == 'swap':
                    exposure = notional
                elif kind == 'cds_sold':
                    exposure = notional * max(1.0, reference) if reference is not None else notional
                else:
                    exposure = -notional * (reference if reference is not None else 1.0)
            else:
                exposure = 0.0 if currency == fund_currency else notional
                if underlying is None or asset not in underlying:
                    key = currency
        elif kind == 'future':
            market_value = 0.0  # margined: its gains are in the margin account
        if overrides is not None and asset in overrides.index and pd.notna(overrides[asset]):
            exposure = float(overrides[asset])
        elif kind == 'option':
            raise ValueError('The exposure of the option {} must be given (overrides)'.format(asset))
        exposure *= float((signs or {}).get(asset, 1.0))
        duration = durations.get(asset, np.nan)
        rows.append((asset, kind, market_value, exposure, key, (hedge or {}).get(asset), asset in set(exempt),
                     duration, maturities.get(asset, duration)))
    table = pd.DataFrame(rows, columns=['asset'] + COLUMNS).set_index('asset')
    if nav is not None:
        cash = float(nav) - table['market_value'].sum()
        table.loc[BASE_CASH] = ['cash', cash, cash, BASE_CASH, None, False, np.nan, np.nan]
    for name, amount in (financing if financing is not None else pd.Series(dtype=float)).items():
        if name in table.index:
            raise ValueError('The financing {} has the name of a position'.format(name))
        table.loc[name] = ['financing', 0.0, abs(float(amount)), name, None, False, np.nan, np.nan]
    return table


def _groups(table):
    return table['hedge'].where(table['hedge'].notna(), table['underlying'])


def duration_netting(equivalent, maturity):
    """Exposure of interest rate derivatives netted by duration (Annex III, CESR/10-788 Box 7).

    :param equivalent: duration-equivalent positions, ``exposure x duration / target duration`` (signed)
    :param maturity: their maturities in years
    :return: the exposure, in the unit of ``equivalent``
    """
    bucket = np.searchsorted(np.asarray(MATURITY_BUCKETS), np.asarray(maturity, float), side='left')
    remaining = np.array([np.asarray(equivalent, float)[bucket == b].sum() for b in range(len(MATURITY_BUCKETS) + 1)])
    total = 0.0
    for gap, weight in enumerate(DURATION_WEIGHTS, start=1):
        for i in range(len(remaining) - gap):
            j = i + gap
            if remaining[i] * remaining[j] < 0:
                matched = min(abs(remaining[i]), abs(remaining[j]))
                total += weight * matched
                remaining[i] -= np.sign(remaining[i]) * matched
                remaining[j] -= np.sign(remaining[j]) * matched
    return total + np.abs(remaining).sum()


def _split_duration(table, target_duration):
    """The derivatives netted by duration, and their exposure; the rest of the table."""
    if target_duration is None:
        return 0.0, table
    netted = (table['kind'].isin(DERIVATIVES) & table['duration'].notna() & table['hedge'].isna()
              & ~table['exempt'].astype(bool))
    if not netted.any():
        return 0.0, table
    rows = table[netted]
    equivalent = rows['exposure'] * rows['duration'] / float(target_duration)
    return duration_netting(equivalent, rows['maturity']), table[~netted]


def leverage(table, nav, commitment_cash=True, target_duration=None):
    """Gross, commitment and UCITS commitment exposures and leverages.

    :param table: exposures as given by :func:`exposures`
    :param nav: net assets of the fund
    :param commitment_cash: count the cash in the fund currency in the commitment method
    :param target_duration: target duration of the fund in years, to net the interest rate derivatives by duration;
        None not to
    :return: Series with ``gross_exposure``, ``commitment_exposure``, ``ucits_exposure`` (fund currency) and
        ``gross``, ``commitment``, ``ucits`` (ratios to the NAV; 1.0 is 100%)
    """
    for column in ('duration', 'maturity'):
        if column not in table:
            table = table.assign(**{column: np.nan})
    exposure = table['exposure'].astype(float)
    gross = exposure[table['kind'] != 'cash'].abs().sum()

    counted = table[~table['exempt'].astype(bool)]
    if commitment_cash:
        cash = counted['kind'] == 'cash'
        counted = counted.assign(exposure=counted['exposure'].where(~cash, counted['exposure'].clip(lower=0.0)))
    else:
        counted = counted[counted['kind'] != 'cash']
    by_duration, counted = _split_duration(counted, target_duration)
    commitment = counted['exposure'].groupby(_groups(counted)).sum().abs().sum() + by_duration

    traded = table[~table['exempt'].astype(bool) & (table['kind'] != 'cash')]
    by_duration, traded = _split_duration(traded, target_duration)
    financed = traded['kind'] == 'financing'
    traded, financing = traded[~financed], traded.loc[financed, 'exposure'].abs().sum()
    derivative = traded['kind'].isin(DERIVATIVES)
    groups = _groups(traded)
    d = traded['exposure'].where(derivative, 0.0).groupby(groups).sum()
    s = traded['exposure'].where(~derivative, 0.0).groupby(groups).sum()
    offset = np.sign(d) * np.sign(s) < 0
    ucits = np.where(offset, np.maximum(d.abs() - s.abs(), 0.0), d.abs()).sum() + by_duration + financing

    nav = float(nav)
    return pd.Series({'gross_exposure': gross, 'commitment_exposure': commitment, 'ucits_exposure': ucits,
                      'gross': gross / nav, 'commitment': commitment / nav, 'ucits': ucits / nav})


def leverage_history(strategy, nav, commitment_cash=True, target_duration=None, **options):
    """:func:`leverage` at every valuation date.

    :param nav: net assets of the fund by date (``history.fund['aum']``)
    :param options: the arguments of :func:`exposures`
    :return: DataFrame by date
    """
    rows = {}
    for date in strategy.dates:
        if date not in nav.index or not nav[date]:
            continue
        table = exposures(strategy, date, nav=nav[date], **options)
        rows[date] = leverage(table, nav[date], commitment_cash, target_duration)
    return pd.DataFrame(rows).T


def check_hedges(table, strategy, date, asset_classes, window=250, stress=0.05):
    """Test the hedging sets of ``table`` against the criteria the data can test (CESR/10-788 Box 8; AIFMD Article
    8(3)): the positions relate to the same asset class (d), the hedge reduces the risk (b), and it is efficient in
    stressed markets (e).

    The positions held at ``date`` are applied to the price changes of the ``window`` previous valuation dates. The
    hedged leg is the securities of the set (the positions of the sign of the largest exposure if it has none); the
    risk reduction is ``1 - std(set) / std(hedged leg)``; the stress reduction is ``1 - loss of the set / loss of the
    hedged leg`` on the dates the hedged leg loses most (the share ``stress`` of the dates). The criteria (a) (no aim
    of return) and (c) (the specific risks offset too: not a short on another, correlated share) are left to
    judgement: a set of a single share against a derivative on another share fails (c) whatever its correlation.

    :param asset_classes: mapping from asset to its asset class
    :return: DataFrame by hedging set: ``assets``, ``same_class``, ``risk_reduction``, ``stress_reduction``,
        ``passes`` (same class and both reductions positive)
    """
    date = pd.Timestamp(date)
    held = holdings(strategy.trades, strategy.closes, strategy.ratios)
    position = held.loc[date]
    closes = strategy.closes.ffill()
    end = closes.index.get_loc(date)
    changes = closes.iloc[max(end - window, 0):end + 1].diff().iloc[1:]
    rows = {}
    for name, members in table[table['hedge'].notna()].groupby('hedge'):
        assets = [asset for asset in members.index if asset in position.index]
        if not assets:
            continue
        pnl = changes[assets].fillna(0.0) * position[assets]
        securities = [a for a in assets if not members.at[a, 'kind'] in DERIVATIVES]
        if not securities:
            sign = np.sign(members.loc[assets, 'exposure'].sum())
            securities = [a for a in assets if np.sign(members.at[a, 'exposure']) == sign]
        hedged, combined = pnl[securities].sum(axis=1), pnl.sum(axis=1)
        risk = 1.0 - combined.std() / hedged.std() if hedged.std() > 0 else np.nan
        worst = hedged <= hedged.quantile(stress)
        loss = -hedged[worst].mean()
        stressed = 1.0 - (-combined[worst].mean()) / loss if loss > 0 else np.nan
        classes = {asset_classes.get(asset) for asset in assets}
        same = len(classes) == 1 and None not in classes
        rows[name] = {'assets': assets, 'same_class': same, 'risk_reduction': risk, 'stress_reduction': stressed,
                      'passes': bool(same and risk > 0 and stressed > 0)}
    return pd.DataFrame.from_dict(rows, orient='index')


def check_exemptions(table):
    """Whether the derivatives exempted under Article 8(5) are covered: a derivative combined with cash equivalents
    is the same as holding the asset only if the cash covers its exposure.

    :return: Series with ``exempt_exposure`` (absolute), ``cash`` (positive cash in the fund currency and cash
        accounts) and ``covered``
    """
    exempt = table.loc[table['exempt'].astype(bool), 'exposure'].abs().sum()
    cash = table.loc[table['kind'] == 'cash', 'exposure'].clip(lower=0.0).sum()
    return pd.Series({'exempt_exposure': exempt, 'cash': cash, 'covered': bool(cash >= exempt - 1e-9)})
