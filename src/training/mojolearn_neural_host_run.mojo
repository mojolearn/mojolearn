# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN half of `_mojolearn_neural_host` (lane rs-neural, wave 8 run split,
from bindings/_mojolearn_neural_host.mojo): the bodies its doors ran with the
GIL released. The doors keep the address and parameter unpacking, release the
GIL around each call exactly where they did, and pack the returned count.
Typed Mojo only, no Python import (tools/python_free_dirs.sh). Same
statements in the same order, so the bits are unchanged."""
from core.hostptr import copy_f32, f32_ptr, read_f32
from training.mojolearn_neural_host_impl import _transformer_weights_from
from transformer.host.transformer_block_host import transformer_host_forward
from transformer.block_options import BlockOptions


# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (`mlp_forward_logits_run`, MLPInference's 8-16-3 logits.)


def transformer_forward_fresh_run(
    a: List[Int], b: Int, l: Int, dm: Int, nh: Int, nkv: Int, hd: Int, it: Int, window: Int,
    opts: BlockOptions, what: String,
) raises -> Int:
    """Stateless prefill from a zero cache of capacity L (or a window ring)
    in `transformer_forward`'s 13 + 11 address layout; only y (a[12]) is
    written. Returns the cached-token count."""
    var w = _transformer_weights_from(a, dm, nh, nkv, hd, it, l, opts, what)
    var x = read_f32(a[0], b * l * dm)
    var out = transformer_host_forward(
        w, x, b, l, l, 0, window, List[Float32](), List[Float32](), False
    )
    copy_f32(out.y.unsafe_ptr(), f32_ptr(a[12]), len(out.y))
    return out.cached_tokens
