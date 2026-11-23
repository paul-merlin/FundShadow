"""fundattrib: transaction-based performance attribution of open-ended funds, from the fund to the investor."""

from fundattrib.attribution import (COMPONENTS, Decomposition, aggregate, decompose, decompose_timeseries, holdings,
                                    timing_test)
from fundattrib.fees import PerformanceFee
from fundattrib.flows import FlowSplit, flow_driven_trades, split_flows
from fundattrib.fund import FundHistory, ShareClass, run_fund, valuation_dates
from fundattrib.portfolio import lagged_prices

__all__ = ['COMPONENTS', 'Decomposition', 'FlowSplit', 'FundHistory', 'PerformanceFee', 'ShareClass', 'aggregate',
           'decompose', 'decompose_timeseries', 'flow_driven_trades', 'holdings', 'lagged_prices', 'run_fund',
           'split_flows', 'timing_test', 'valuation_dates']
__version__ = '0.1.0.dev0'
