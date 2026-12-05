# SPDX-License-Identifier: Apache-2.0
"""mojolearn.conformal builds MAPIE's default estimators after the linear family's owner is connected: in every
import order (load_all's fixed order, as `python -m mojolearn` runs it, and a lazy first import). 0.9.1's build
raised ValueError 'lr_constructor_parameters' in both."""
import subprocess
import sys

import pytest


@pytest.mark.parametrize("code", [
    "from mojolearn import _families; _families.load_all()",
    "import mojolearn; from mojolearn.conformal import SplitConformalClassifier; SplitConformalClassifier()",
    "import mojolearn.conformal, mojolearn.linear_model; mojolearn.linear_model.LogisticRegression()",
])
def test_conformal_loads_in_every_import_order(code):
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-2000:]
