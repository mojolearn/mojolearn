# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native CPU inference owners shared by the public binding and descriptor provider."""
from core.host_finite_scan import host_all_finite_list
from std.memory import unsafe_memcpy
from core.hostptr import copy_f32, f32_ptr, read_f32, read_i32
# the per-call Mamba blocks of the CPU column: the one body (this file held a copy of each), imported back by name
from mamba.host.mamba_host_shell_impl import _mamba1_run, _mamba2_run, _mamba3_run
from training.host.samba_ops_oracle import (
    host_samba_embedding_forward,
    host_samba_linear_forward,
    host_samba_rms_norm_forward,
)
from transformer.numeric_profile_parts_sabotage import np_parts_sabotage_host
from transformer.host.transformer_block_host import (
    transformer_host_forward,
    transformer_host_weights,
    transformer_host_weights_opts,
)
# a block's weights from the 13 + 11 address layout: the one reading
from transformer.transformer_host_binding_impl import _host_weights_from as _transformer_weights_from
from transformer.block_options import (
    BLOCK_OPTION_ADDRS,
    BLOCK_OPTION_PARAMS,
    BlockOptions,
)


def _finite(values: List[Float32], what: String) raises:
    # parallel: the one host finite scan (was a serial isfinite loop)
    if not host_all_finite_list(values):
        raise Error(what + " is not finite")


def _write(addr: Int, values: List[Float32], n: Int) raises:
    """`_mojolearn_mamba_host`'s `_write`: a length-checked copy out, so a
    state piece that came back the wrong size is an error by name rather
    than a buffer overrun."""
    if len(values) != n:
        raise Error(
            String("neural host: internal length mismatch, ")
            + String(len(values))
            + " values for a buffer of "
            + String(n)
        )
    if n > 0:
        copy_f32(values.unsafe_ptr(), f32_ptr(addr), n)


def _run_forward(
    a: List[Int], b: Int, l: Int, dm: Int, nh: Int, nkv: Int, hd: Int,
    it: Int, smax: Int, s0: Int, window: Int, opts: BlockOptions,
    parts: Int = 0, weights_admitted: Bool = False,
) raises -> Int:
    """`a` is the device binding's thirteen: x, the nine weights, k_cache,
    v_cache, y_out, then the eleven optional addresses (zeros when
    absent). The caches are read at entry and written back. `parts` is the
    block's parts mask (core/numeric_profile_parts.mojo; 0 = fp32_v1, the
    default, unchanged), under the host sabotage arms
    (core/numeric_profile_parts_sabotage.mojo). `weights_admitted`: the C
    member admitted the weight bytes at their load (HOST_WEIGHTS_ADMITTED_OP_BIT,
    transformer/neural_entry_table.mojo): no value pass over them per call."""
    if b <= 0 or l <= 0:
        raise Error("transformer: B and L must be positive")
    if smax <= 0:
        raise Error("transformer: max_tokens must be positive")
    if window < 0:
        raise Error("transformer: window must be >= 0 (0 = full causal)")
    if dm <= 0 or nh <= 0 or nkv <= 0 or hd <= 0 or it <= 0:
        raise Error("transformer: d_model, n_heads, n_kv_heads, head_dim and intermediate must be positive")
    var qw = nh * hd
    var kw = nkv * hd
    var w = _transformer_weights_from(a, dm, nh, nkv, hd, it, smax, opts, String("transformer"), weights_admitted)
    var cap = smax
    if window > 0:
        cap = window
    var cache_n = b * nkv * cap * hd
    var k_in = read_f32(a[10], cache_n)
    var v_in = read_f32(a[11], cache_n)
    var x = read_f32(a[0], b * l * dm)
    var out = transformer_host_forward(w, x, b, l, smax, s0, window, k_in, v_in, parts=np_parts_sabotage_host(parts))
    _write(a[12], out.y, b * l * dm)
    _write(a[10], out.k_cache, cache_n)
    _write(a[11], out.v_cache, cache_n)
    return out.cached_tokens


def _run_decode_steps(
    a: List[Int], b: Int, n: Int, dm: Int, nh: Int, nkv: Int, hd: Int,
    it: Int, smax: Int, s0: Int, window: Int, opts: BlockOptions,
) raises -> Int:
    """`n` decode tokens per row in one call: `a` is `_run_forward`'s layout
    with x and y_out the caller's (B, n, d_model) slabs. Token t of every row
    is copied into a (B, d_model) buffer, the block runs at L = 1 on the
    carried caches, and the row results are copied back, so the bytes are n
    `transformer_decode_step` calls' (the shipped CPU binding's
    `transformer_decode_steps`, which TransformerDecodeSession.decode calls on
    the host route; `_mojolearn_transformer_host` has the same entry).
    Serial by nature: each token reads the cache the previous one wrote."""
    if b <= 0 or n <= 0 or dm <= 0:
        raise Error("transformer decode: B, n_tokens and d_model must be positive")
    var row = b * dm
    var xt = List[Float32](length=row, fill=Float32(0.0))
    var yt = List[Float32](length=row, fill=Float32(0.0))
    var src = f32_ptr(a[0])
    var dst = f32_ptr(a[12])
    var at = a.copy()
    at[0] = Int(xt.unsafe_ptr())
    at[12] = Int(yt.unsafe_ptr())
    var cached = s0
    for t in range(n):  # driver-loop: over autoregressive decode tokens (each reads the cache the previous one wrote)
        for r in range(b):  # driver-loop: over the batch rows, token t's row copy in
            unsafe_memcpy(dest=xt.unsafe_ptr() + r * dm, src=src + (r * n + t) * dm, count=dm)
        cached = _run_forward(at, b, 1, dm, nh, nkv, hd, it, smax, cached, window, opts)
        for r in range(b):  # driver-loop: over the batch rows, token t's row copy out
            unsafe_memcpy(dest=dst + (r * n + t) * dm, src=yt.unsafe_ptr() + r * dm, count=dm)
    _ = xt^
    _ = yt^
    return cached
