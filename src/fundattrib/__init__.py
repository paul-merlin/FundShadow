"""fundattrib: transaction-based performance attribution of open-ended funds, from the fund to the investor."""

from fundattrib.attribution import (COMPONENTS, Decomposition, aggregate, decompose, decompose_timeseries, holdings,
                                    timing_test)
from fundattrib.flows import FlowSplit, flow_driven_trades, split_flows

__all__ = ['COMPONENTS', 'Decomposition', 'FlowSplit', 'aggregate', 'decompose', 'decompose_timeseries',
           'flow_driven_trades', 'holdings', 'split_flows', 'timing_test']
__version__ = '0.1.0.dev0'
