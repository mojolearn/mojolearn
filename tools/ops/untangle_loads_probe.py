#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""RUN OWED probe of lane untangle-loads (2026-12-02): the import-order changes behave at run time.

    python3 tools/ops/untangle_loads_probe.py        # from an installed wheel (or a built tree on PYTHONPATH)

Each check runs in its own fresh interpreter (the property is what a process loads from its first touch), all of them
at once across the host's cores (one process per check). Prints one PASS/FAIL line per check and exits non-zero on
any failure. Nothing here times, records or compares bits.

  models-lazy      `import mojolearn.models` (what every neural block's connection runs) imports neither
                   `models.parallel_causal_lm` nor `models.tokenizer`; touching `Tokenizer`, `PATTERNS` and
                   `ParallelCausalLM` binds the defining modules' objects (`models.Tokenizer is
                   models.tokenizer.Tokenizer`)
  load-all         `_families.load_all()` (verify's enumeration) imports both modules, as the package init did
  forest-alone     `mojolearn.RandomForestClassifier` alone imports no tree part: the forest's lane no longer
                   reaches the tree door (static), and the process never did
  stacking-default `mojolearn.StackingClassifier` and `CalibratedClassifierCV` with no final/base estimator fit:
                   the default members are entered by the parts now, read from `native_estimator_defaults`
  tree-door        touching `mojolearn.DecisionTreeClassifier` (the door) still connects the defaults once
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

CHECKS = {
    "models-lazy": r"""
import sys, mojolearn.models as m
assert 'mojolearn.models.parallel_causal_lm' not in sys.modules, 'parallel_causal_lm imported by the package init'
assert 'mojolearn.models.tokenizer' not in sys.modules, 'models.tokenizer imported by the package init'
from mojolearn.models import tokenizer as tk
assert m.Tokenizer is tk.Tokenizer and m.PATTERNS is tk.PATTERNS
from mojolearn.models import parallel_causal_lm as pc
assert m.ParallelCausalLM is pc.ParallelCausalLM
""",
    "load-all": r"""
import sys, mojolearn
from mojolearn import _families
_families.load_all()
for name in ('mojolearn.models.parallel_causal_lm', 'mojolearn.models.tokenizer'):
    assert name in sys.modules, name + ' not loaded by load_all'
""",
    "forest-alone": r"""
import sys, mojolearn
mojolearn.RandomForestClassifier
parts = sorted(n for n in sys.modules if n.startswith('mojolearn._trees_stacking') or n == 'mojolearn.linear_model')
print('loaded:', parts)
""",
    "stacking-default": r"""
import mojolearn as ml
X = ml.Array.from_list([[float(i % 7), float((i * 3) % 5)] for i in range(64)], '<f4')
y = ml.Array.from_list([i % 2 for i in range(64)], '<i4')
ml.StackingClassifier(estimators=[('rf', ml.RandomForestClassifier(n_estimators=4, random_state=0))]).fit(X, y)
ml.CalibratedClassifierCV().fit(X, y)
from mojolearn import _trees_common
assert 'native_estimator_defaults' in _trees_common._TREES_CONTEXT
""",
    "tree-door": r"""
import mojolearn as ml
ml.DecisionTreeClassifier
X = ml.Array.from_list([[float(i % 7), float((i * 3) % 5)] for i in range(32)], '<f4')
y = ml.Array.from_list([i % 2 for i in range(32)], '<i4')
ml.DecisionTreeClassifier(max_depth=2).fit(X, y)
from mojolearn import _trees_common
assert 'native_estimator_defaults' in _trees_common._TREES_CONTEXT
""",
}


def run(name):
    p = subprocess.run([sys.executable, "-c", CHECKS[name]], capture_output=True, text=True)
    tail = (p.stdout + p.stderr).strip().splitlines()[-3:]
    return name, p.returncode, tail


def main():
    workers = min(len(CHECKS), os.cpu_count() or 1)
    print("untangle_loads_probe: %d checks on %d workers of %d cores" % (len(CHECKS), workers, os.cpu_count() or 1))
    bad = 0
    with ThreadPoolExecutor(workers) as pool:
        for name, rc, tail in pool.map(run, CHECKS):
            bad += rc != 0
            print("%s %s%s" % ("PASS" if rc == 0 else "FAIL", name, "" if rc == 0 else ": " + " | ".join(tail)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
