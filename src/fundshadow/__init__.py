"""FundShadow: rebuilds an open-ended fund from its transactions and attributes its performance down to the investor,
including the cost of investor flows."""

from fundshadow.attribution import (COMPONENTS, Decomposition, aggregate, decompose, decompose_timeseries, holdings,
                                    holdings_at, timing_test)
from fundshadow.checks import check_inputs, reconcile, reconciliation_summary
from fundshadow.fees import PerformanceFee
from fundshadow.flows import FlowSplit, flow_driven_trades, split_flows
from fundshadow.fund import FundHistory, ShareClass, run_fund, valuation_dates
from fundshadow.portfolio import lagged_prices

__all__ = ['COMPONENTS', 'Decomposition', 'FlowSplit', 'FundHistory', 'PerformanceFee', 'ShareClass', 'aggregate',
           'check_inputs', 'decompose', 'decompose_timeseries', 'flow_driven_trades', 'holdings', 'holdings_at',
           'lagged_prices', 'reconcile', 'reconciliation_summary', 'run_fund', 'split_flows', 'timing_test',
           'valuation_dates']
__version__ = '0.1.0.dev0'
