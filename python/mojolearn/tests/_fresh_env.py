# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Run a test under environment switches the product reads once per process.

The product reads its route switches (MOJOLEARN_ARENA_RANGES, MOJOLEARN_XPREP_BLOCKED,
MOJOLEARN_SCALER_DIRECT, MOJOLEARN_XPREP_R3_OFF, MOJOLEARN_XPREP_PROFILE, MOJOLEARN_XN_OLD_ITEMS, ...)
the first time a call needs them and never again (core/env_int_once.mojo), so a test can no
longer flip one with `monkeypatch.setenv` in the middle of a process. These helpers start a
fresh interpreter with the switches set instead. When the running process already has the
requested values (the usual unset defaults) the work runs in place, with no subprocess.

    if not fresh_node(request, {"MOJOLEARN_ARENA_RANGES": "0"}):
        return                       # the parent: the node ran (and passed) in the child
    ...                              # the child, or a process that already matches

    value = fresh_value(__name__, "_child_fn", {"MOJOLEARN_ARENA_RANGES": "0"}, arg1, arg2)
"""
import json
import os
import subprocess
import sys

import pytest

#: What an unset switch means to the product (the readers' defaults).
_DEFAULTS = {
    "MOJOLEARN_ARENA_RANGES": "1",
    "MOJOLEARN_XPREP_BLOCKED": "1",
    "MOJOLEARN_SCALER_DIRECT": "1",
    "MOJOLEARN_XPREP_R3_OFF": "",
    "MOJOLEARN_XPREP_PROFILE": "0",
    "MOJOLEARN_XN_OLD_ITEMS": "",
}
_CHILD = "MOJOLEARN_TEST_FRESH_NODE"
_RESULT = "@@MOJOLEARN_FRESH_RESULT@@"


def _matches(env):
    for key, value in env.items():
        want = _DEFAULTS.get(key, "") if value is None else value
        if os.environ.get(key, _DEFAULTS.get(key, "")) != want:
            return False
    return True


def _child_env(env):
    child = dict(os.environ)
    for key, value in env.items():
        if value is None:
            child.pop(key, None)
        else:
            child[key] = value
    # the child resolves `mojolearn` and the test modules exactly as this process did
    child["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    return child


def fresh_node(request, env):
    """True when the test body should run here: this process already has `env`, or it is the
    child started for this node. Otherwise run this node in a fresh interpreter with `env`
    set, fail with its output if it failed, skip if it skipped, and return False."""
    node = request.node.nodeid
    if os.environ.get(_CHILD) == node or _matches(env):
        return True
    child = _child_env(env)
    child[_CHILD] = node
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rs", node],
        cwd=str(request.config.rootpath), env=child, capture_output=True, text=True,
    )
    out = (proc.stdout + proc.stderr)[-6000:]
    if proc.returncode != 0:
        pytest.fail("fresh-process run of %s with %r failed (rc=%d):\n%s" % (node, env, proc.returncode, out),
                    pytrace=False)
    if " passed" not in proc.stdout and " skipped" in proc.stdout:
        pytest.skip("skipped in the fresh process: " + proc.stdout.strip().splitlines()[-1])
    return False


def fresh_value(module, function, env, *args):
    """`module.function(*args)` (JSON in, JSON out) in a process that has `env`: here when it
    already does, else in a fresh interpreter."""
    if _matches(env):
        return json.loads(json.dumps(getattr(sys.modules[module], function)(*args)))
    code = ("import importlib, json, sys\n"
            "m = importlib.import_module(sys.argv[1])\n"
            "r = getattr(m, sys.argv[2])(*json.loads(sys.argv[3]))\n"
            "sys.stdout.write('\\n' + sys.argv[4] + json.dumps(r) + '\\n')\n")
    proc = subprocess.run([sys.executable, "-c", code, module, function, json.dumps(list(args)), _RESULT],
                          env=_child_env(env), capture_output=True, text=True)
    if proc.returncode != 0 or _RESULT not in proc.stdout:
        pytest.fail("fresh-process %s.%s with %r failed (rc=%d):\n%s"
                    % (module, function, env, proc.returncode, (proc.stdout + proc.stderr)[-6000:]), pytrace=False)
    return json.loads(proc.stdout.rsplit(_RESULT, 1)[1].strip())
