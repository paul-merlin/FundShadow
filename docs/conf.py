"""Sphinx configuration: build with ``sphinx-build -W docs docs/_build``."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import fundshadow  # noqa: E402

project = 'FundShadow'
author = 'Paul Merlin'
copyright = '2026, Paul Merlin'
release = fundshadow.__version__

extensions = ['sphinx.ext.autodoc', 'sphinx.ext.viewcode', 'myst_parser']
source_suffix = {'.rst': 'restructuredtext', '.md': 'markdown'}
exclude_patterns = ['_build', 'extra']
# served at the root of the site: llms.txt, the summary for language models
html_extra_path = ['extra']
myst_heading_anchors = 3

autodoc_member_order = 'bysource'
autodoc_default_options = {'members': True, 'undoc-members': False}
autodoc_typehints = 'none'

html_theme = 'furo'
html_title = 'FundShadow'

# pandas and numpy types of the annotations, without intersphinx so that the build needs no network
nitpick_ignore = [('py:class', 'pandas.DataFrame'), ('py:class', 'pandas.Series'), ('py:class', 'pd.DataFrame'),
                  ('py:class', 'pd.Series'), ('py:class', 'pd.Timestamp')]
