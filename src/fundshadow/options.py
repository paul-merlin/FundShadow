"""Listed options: prices supplied or computed (Black, or a numerical model for American options), delta
exposure, exercise.

An option is bought for its premium: it is an asset like any other, valued at its price, the premium times the
multiplier per contract. Its prices are supplied (the settlement prices of the exchange, or those of the fund
administrator), or computed with QuantLib (``pip install fundshadow[pricing]``) from the underlying, its volatility,
the interest rate and the dividends:

* on a future, the forward is the price of the future (Black-76);
* on a stock or an index, the forward is the spot carried at the interest rate less the dividends
  (Black-Scholes-Merton), given as a continuous yield or as discrete dividends (amounts at their ex-dates);
* European options without discrete dividends are priced by the Black formula, American options and options on
  underlyings with discrete dividends by finite differences, which value the early exercise.

An option is exercised (or assigned, when written) at expiry if it is in the money, or before for an American
option when the executions say so. The exercised contracts are closed at their intrinsic value from the close of
the underlying (at expiry, at the supplied price of that date if any). With physical settlement, they also deliver
the underlying, bought (call held, put written) or sold at the close: with the intrinsic value received, the fund
pays the strike.

Usage::

    prices = prices.join(option_prices(options, prices, dates, volatilities, rates))
    executions, prices = prepare_options(options, executions, prices, dates)
    strategy = build_strategy(executions, prices, fx, currencies, 'EUR', dates)
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


def _ql():
    try:
        import QuantLib
    except ImportError as error:  # pragma: no cover
        raise ImportError('Computing option prices needs QuantLib: pip install fundshadow[pricing]') from error
    return QuantLib


@dataclass
class Option:
    """Static data of a listed option.

    :param asset: identifier of the option, its column in the prices
    :param underlying: column of the underlying in the prices (a future, a stock or an index)
    :param kind: 'call' or 'put'
    :param strike: strike, in the unit of the price of the underlying
    :param expiry: last trading day, at whose close the option is exercised or expires
    :param multiplier: units of the underlying per contract (10 for an option on the Euro Stoxx 50 index)
    :param model: 'black' on a future, 'black_scholes' on a stock or an index
    :param settlement: 'cash' or 'physical'
    :param style: 'european' or 'american'
    """
    asset: str
    underlying: str
    kind: str
    strike: float
    expiry: pd.Timestamp
    multiplier: float = 1.0
    model: str = 'black_scholes'
    settlement: str = 'cash'
    style: str = 'european'

    def __post_init__(self):
        if self.kind not in ('call', 'put'):
            raise ValueError("kind must be 'call' or 'put'")
        if self.model not in ('black', 'black_scholes'):
            raise ValueError("model must be 'black' or 'black_scholes'")
        if self.settlement not in ('cash', 'physical'):
            raise ValueError("settlement must be 'cash' or 'physical'")
        if self.style not in ('european', 'american'):
            raise ValueError("style must be 'european' or 'american'")
        self.expiry = pd.Timestamp(self.expiry)

    @property
    def sign(self):
        return 1.0 if self.kind == 'call' else -1.0

    def intrinsic(self, underlying):
        return np.maximum(self.sign * (np.asarray(underlying, float) - self.strike), 0.0)


def _series(value, dates):
    """A number, or a Series by date carried forward, at ``dates``."""
    if isinstance(value, pd.Series):
        value = value.sort_index()
        return value.reindex(value.index.union(dates)).ffill().reindex(dates).to_numpy(float)
    return np.full(len(dates), float(value))


def _black(option, underlying, volatility, rate, dividend, dates):
    """Premium (per unit of underlying) and delta at each date before expiry, by the Black formula."""
    ql = _ql()
    payoff = ql.PlainVanillaPayoff(ql.Option.Call if option.kind == 'call' else ql.Option.Put, option.strike)
    years = (option.expiry - dates).days.to_numpy() / 365.0
    premium, delta = np.full(len(dates), np.nan), np.full(len(dates), np.nan)
    for k in np.flatnonzero((years > 0) & ~np.isnan(underlying) & ~np.isnan(volatility)):
        discount = np.exp(-rate[k] * years[k])
        forward = underlying[k]
        if option.model == 'black_scholes':
            forward *= np.exp((rate[k] - dividend[k]) * years[k])
        calculator = ql.BlackCalculator(payoff, forward, volatility[k] * np.sqrt(years[k]), discount)
        premium[k] = calculator.value()
        # derivative with respect to the underlying: the future, or the spot
        delta[k] = calculator.deltaForward() * (1.0 if option.model == 'black' else forward / underlying[k])
    return premium, delta


# time steps and points of the underlying of the finite differences
FD_GRID = (200, 200)


def _numerical(option, underlying, volatility, rate, dividend, discrete, dates):
    """Premium and delta at each date before expiry by finite differences (American exercise, discrete dividends)."""
    ql = _ql()
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    day_count, calendar = ql.Actual365Fixed(), ql.NullCalendar()
    payoff = ql.PlainVanillaPayoff(ql.Option.Call if option.kind == 'call' else ql.Option.Put, option.strike)
    expiry = ql.Date(option.expiry.day, option.expiry.month, option.expiry.year)
    premium, delta = np.full(len(dates), np.nan), np.full(len(dates), np.nan)
    try:
        for k in np.flatnonzero((dates < option.expiry) & ~np.isnan(underlying) & ~np.isnan(volatility)):
            today = ql.Date(dates[k].day, dates[k].month, dates[k].year)
            settings.evaluationDate = today
            curve = ql.YieldTermStructureHandle(ql.FlatForward(today, rate[k], day_count))
            # the forward of a future is its price: its "dividend" is the interest rate
            income = curve if option.model == 'black' else ql.YieldTermStructureHandle(
                ql.FlatForward(today, 0.0 if discrete is not None else dividend[k], day_count))
            process = ql.BlackScholesMertonProcess(
                ql.QuoteHandle(ql.SimpleQuote(underlying[k])), income, curve,
                ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, calendar, volatility[k], day_count)))
            exercise = (ql.AmericanExercise(today, expiry) if option.style == 'american'
                        else ql.EuropeanExercise(expiry))
            instrument = ql.VanillaOption(payoff, exercise)
            upcoming = None
            if discrete is not None and option.model == 'black_scholes':
                upcoming = discrete[(discrete.index > dates[k]) & (discrete.index <= option.expiry)]
            if upcoming is not None and len(upcoming):
                schedule = ql.DividendVector([ql.Date(day.day, day.month, day.year) for day in upcoming.index],
                                             [float(amount) for amount in upcoming])
                engine = ql.FdBlackScholesVanillaEngine(process, schedule, *FD_GRID)
            else:
                engine = ql.FdBlackScholesVanillaEngine(process, *FD_GRID)
            instrument.setPricingEngine(engine)
            premium[k], delta[k] = instrument.NPV(), instrument.delta()
    finally:
        settings.evaluationDate = previous
    return premium, delta


def option_prices(options, prices, dates, volatilities, rates=0.0, dividends=0.0, greeks=False,
                  discrete_dividends=None):
    """Premiums of the options (per unit of underlying, as quoted) at ``dates``, and their intrinsic value from the
    expiry.

    :param prices: closes of the underlyings
    :param volatilities: mapping from option to its implied volatility (a number or a Series by date)
    :param rates: interest rate, continuously compounded (a number, a Series by date, or a mapping from option)
    :param dividends: dividend yield of the underlying, continuously compounded, for 'black_scholes' (same forms)
    :param discrete_dividends: mapping from underlying to its dividends, amounts in the unit of its price indexed by
        ex-date, which replace its dividend yield
    :param greeks: also return the deltas
    :return: DataFrame of premiums, one column per option, and with ``greeks`` the DataFrame of deltas
    """
    dates = pd.DatetimeIndex(dates)
    underlyings = prices.reindex(prices.index.union(dates)).ffill().reindex(dates)

    def pick(value, option):
        return value.get(option.asset, 0.0) if isinstance(value, dict) else value

    premiums, deltas = {}, {}
    for option in options:
        underlying = underlyings[option.underlying].to_numpy(float)
        discrete = (discrete_dividends or {}).get(option.underlying)
        if discrete is not None:
            discrete = discrete.sort_index()
            discrete.index = pd.DatetimeIndex(discrete.index)
        inputs = (option, underlying, _series(volatilities[option.asset], dates), _series(pick(rates, option), dates),
                  _series(pick(dividends, option), dates))
        if option.style == 'american' or (discrete is not None and option.model == 'black_scholes'):
            premium, delta = _numerical(*inputs, discrete, dates)
        else:
            premium, delta = _black(*inputs, dates)
        expired = dates >= option.expiry
        premium[expired] = option.intrinsic(underlying[expired])
        delta[expired] = 0.0
        premiums[option.asset], deltas[option.asset] = premium, delta
    premiums, deltas = pd.DataFrame(premiums, index=dates), pd.DataFrame(deltas, index=dates)
    return (premiums, deltas) if greeks else premiums


def delta_exposure(strategy, options, deltas):
    """Exposure to the underlying of the option positions at each valuation date: contracts x delta x multiplier x
    close of the underlying, in the fund currency (the commitment of an option under the UCITS rules).

    :param deltas: deltas of the options by date (:func:`option_prices` with ``greeks``), or supplied
    """
    from fundshadow.attribution import holdings
    held = holdings(strategy.trades, strategy.closes, strategy.ratios)
    exposure = {}
    for option in options:
        if option.asset in held:
            underlying = strategy.closes[option.underlying]
            exposure[option.asset] = held[option.asset] * deltas[option.asset].reindex(held.index) * \
                option.multiplier * underlying
    return pd.DataFrame(exposure, index=held.index)


def prepare_options(options, executions, prices, dates):
    """Executions and prices of the options, per contract, with their exercise.

    :param executions: executions of the options, with columns ``timestamp``, ``asset``, ``quantity`` (contracts)
        and ``price`` (premium as quoted), and optionally ``exercise``: True for the contracts exercised before
        expiry (a negative quantity for options held, positive for written options assigned), whose price is then
        the intrinsic value. Executions of other assets are returned unchanged
    :param prices: premiums of the options as quoted (supplied, or :func:`option_prices`) and closes of the
        underlyings
    :return: ``(executions, prices)``: executions and prices of the options times their multiplier, with the
        exercises at expiry and the delivery of the underlying for physical settlement
    """
    dates = pd.DatetimeIndex(dates)
    closes = prices.reindex(prices.index.union(dates)).ffill()
    executions = executions.assign(timestamp=pd.to_datetime(executions['timestamp']))
    if 'exercise' in executions:
        exercised = executions['exercise'].fillna(False).astype(bool)
    else:
        exercised = pd.Series(False, index=executions.index)
    executions = executions.drop(columns='exercise', errors='ignore')
    by_asset = {option.asset: option for option in options}
    rows, kept = [], executions[~exercised]
    # exercises before expiry, given in the executions
    for execution in executions[exercised].itertuples():
        option = by_asset[execution.asset]
        day = execution.timestamp.normalize()
        rows.extend(_exercise(option, execution.timestamp, execution.quantity, closes.at[day, option.underlying]))
    # exercise or expiry of the positions still open at expiry
    for option in options:
        if option.expiry > dates[-1]:
            continue
        held = executions.loc[(executions['asset'] == option.asset)
                              & (executions['timestamp'].dt.normalize() <= option.expiry), 'quantity'].sum()
        if held == 0:
            continue
        underlying = closes.at[option.expiry, option.underlying]
        price = closes.at[option.expiry, option.asset] if option.asset in closes else np.nan
        rows.extend(_exercise(option, option.expiry, -held, underlying, price))
    if rows:
        kept = pd.concat([kept, pd.DataFrame(rows)], ignore_index=True)
    multipliers = {option.asset: option.multiplier for option in options}
    kept = kept.assign(price=kept['price'] * kept['asset'].map(multipliers).fillna(1.0))
    prices = prices.copy()
    for option in options:
        if option.asset in prices:
            prices[option.asset] = prices[option.asset] * option.multiplier
    return kept.sort_values('timestamp', kind='stable').reset_index(drop=True), prices


def _exercise(option, timestamp, quantity, underlying, price=np.nan):
    """Trades of ``quantity`` contracts closed by exercise (negative for options held): the options at their
    intrinsic value (or ``price``), and with physical settlement the underlying delivered at the close."""
    intrinsic = float(option.intrinsic(underlying))
    rows = [{'timestamp': timestamp, 'asset': option.asset, 'quantity': quantity,
             'price': intrinsic if np.isnan(price) else price}]
    if option.settlement == 'physical' and intrinsic > 0:
        rows.append({'timestamp': timestamp, 'asset': option.underlying,
                     'quantity': -option.sign * quantity * option.multiplier, 'price': underlying})
    return rows
