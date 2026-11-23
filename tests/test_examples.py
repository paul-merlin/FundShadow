"""The walkthrough runs on freshly generated synthetic data."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples'))
import make_data  # noqa: E402
import walkthrough  # noqa: E402


def test_walkthrough(tmp_path):
    results = walkthrough.main(make_data.main(tmp_path), verbose=False)
    nav = results['nav']
    assert results['investor'].total['pnl_total'] - results['fees'] == pytest.approx(nav.iloc[-1] - nav.iloc[0],
                                                                                      abs=1e-9)
    assert results['dilution'] > 0
    assert max(results['fund'].residuals.values()) < 1e-6
