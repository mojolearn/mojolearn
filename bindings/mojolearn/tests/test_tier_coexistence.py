"""Both GPU tiers of a type-registering binding load side by side in one process.

Mojo's Python type registry is one per process and keys a type by its id. The
identical and fast builds of a GPU binding register the same owner types, so
before the tier became a parameter of each owner (lane fast-tier-coexist,
2026-11-29) the second tier's import aborted inside PyInit ("Error building
multiple Python type objects bound to Mojo type", L40S smoke 88995a9c04), and
`_backend` refused a second tier of the byte LM, Mamba and transformer by name.

Each case loads one binding's two tiers in a fresh process (an abort ends only
that child), in both orders, and checks what the boundary hands back: two
modules, each reading back its own tier, each with its own registered owner
class. A binding a tier does not ship, or an install without one of the tiers,
skips and says which.
"""
import os
import subprocess
import sys

import pytest

#: binding -> one Python type it registers (bindings/<binding>.mojo add_type)
REGISTERING = {
    "_mojolearn_svm": "_SvmResidentLease",
    "_mojolearn_gp": "_GpResidentLease",
    "_mojolearn_decomp": "_TsvdResidentLease",
    "_mojolearn_mamba": "_Mamba1DecodeSession",
    "_mojolearn_transformer": "_TransformerDecodeSession",
    "_mojolearn_byte_lm": "_ByteLMSession",
    # The GPU tokenizer registers no type since its handles moved into its native entry (lane FW-LM2,
    # audit ALM2, wave 6); its two tiers must still load side by side, each with its own module
    # function (and its own entry slot), so the row names the function each tier registers.
    "_mojolearn_x_tokenizer": "x_tokenizer_numeric_mode",
    "_mojolearn_x_fft": "_XFftShtLease",  # lane fft-2: the spherical transforms' device-table lease owner
}

_PROGRAM = r"""
import sys
from mojolearn import _backend
name, owner, order = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
loaded = {}
for mode in order:
    try:
        tier = _backend.load_set(mode)
    except ImportError as error:
        print("SKIP", mode, "tier absent:", str(error).splitlines()[0])
        raise SystemExit(0)
    if not _backend._offers(name, mode) or name in tier.missing:
        print("SKIP", name, "is not built in the", mode, "tier")
        raise SystemExit(0)
    loaded[mode] = getattr(tier, name)
first, second = (loaded[m] for m in order)
assert first is not second, "one module answered both tiers"
reader = _backend._vendor_fn(name).removesuffix("_vendor") + "_numeric_mode"
for mode, module in loaded.items():
    getter = getattr(module, reader, None)
    if getter is not None:
        compiled = _backend._CODE_MODE.get(getter(), "unknown")
        assert compiled == mode, (name, mode, compiled)
classes = [getattr(module, owner) for module in (first, second)]
assert classes[0] is not classes[1], "both tiers share one owner class"
print("OK", name, " ".join(order))
"""


@pytest.mark.needs_gpu
@pytest.mark.needs_fast_tier
@pytest.mark.parametrize("order", ["identical,fast", "fast,identical"])
@pytest.mark.parametrize("name", sorted(REGISTERING))
def test_both_tiers_load_in_one_process(name, order):
    env = dict(os.environ, MOJOLEARN_NUMERIC_MODE=order.split(",")[0])
    done = subprocess.run([sys.executable, "-c", _PROGRAM, name, REGISTERING[name], order],
                          capture_output=True, text=True, env=env, timeout=600)
    assert done.returncode == 0, (done.stdout[-1000:], done.stderr[-2000:])
    last = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else ""
    if last.startswith("SKIP"):
        pytest.skip(last)
    assert last == f"OK {name} {order.replace(',', ' ')}", done.stdout[-1000:]
