"""fundattrib: transaction-based performance attribution of open-ended funds, from the fund to the investor."""

from fundattrib.attribution import (COMPONENTS, Decomposition, aggregate, decompose, decompose_timeseries, holdings,
                                    timing_test)
from fundattrib.flows import flow_driven_trades

__all__ = ['COMPONENTS', 'Decomposition', 'aggregate', 'decompose', 'decompose_timeseries', 'flow_driven_trades',
           'holdings', 'timing_test']
__version__ = '0.1.0.dev0'
