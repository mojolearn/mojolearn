# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`mojolearn.linalg`: the bit-identical FP32 matrix product.

Profile `mojolearn.identical.gemm.fp32.v1`. Contract
`gemm/IDENTICAL_FP32_CONTRACT.md`; kernel `gemm/checks/gemm_identical.mojo`;
oracle `gemm/host/gemm_oracle.mojo::gemm_oracle`.

Everything else this package exposes is an estimator. This is a numerical
primitive, and its audience is anyone who needs a matrix product that returns
the same bits on Apple, NVIDIA and AMD, including people who will never fit a
model here.

THE ONE THING TO READ BEFORE USING THIS MODULE
-----------------------------------------------
**The identity claim belongs to the IDENTICAL build, not to this function
name.** Two builds of the extension can sit in the package
(`python/mojolearn/_backend.py`):

    python/mojolearn/_mojolearn_linalg.so            NUMERIC_FAST, the default
    python/mojolearn/identical/_mojolearn_linalg.so  NUMERIC_IDENTICAL

and `MOJOLEARN_NUMERIC_MODE=identical` in the environment AT IMPORT TIME is
what selects the second. The FAST build runs the SAME kernels on the SAME
path with the fused-multiply-add pin and the flush-to-zero pin compiled away
(`gemm/checks/gemm_identical.mojo`, "WHAT `NUMERIC_FAST` DOES HERE"). It is
a correct GEMM. **It makes no identity claim of any kind**, and contract
section 11.4 declines to promise even that it DIFFERS from the identical one.

Nothing in the returned array distinguishes the two. On Apple they coincide at
both pinned seams -- contract section 4.1 measured Metal fused in both modes,
and `ftz` is a no-op on a flush-to-zero backend -- so a caller who checks by
comparing numbers on one Mac learns nothing at all.

So `matmul` REQUIRES THE IDENTICAL BUILD BY DEFAULT and refuses, loudly and by
name, when it is not the one loaded. DEVIATION 911. The argument, because a
default that raises deserves one:

- The failure being designed against is a user who installs this package for a
  reproducible matrix product, calls `matmul`, gets the fast answer, and
  believes otherwise. That is a wrong answer with no symptom, and the
  contract's own preamble is about exactly this class of thing: a claim that
  cannot be checked is a belief rather than a property.
- The alternative defaults are worse. Defaulting to the fast product means the
  obvious call quietly under-delivers the one guarantee the module exists for.
  Two function names (`matmul` and `matmul_identical`) means the shorter name
  is the trap, and the shorter name is what people type.
- The cost of this default is an exception, on the first call, naming both
  ways forward. That is the loudest possible failure and the cheapest to fix.
  A caller who genuinely wants the fast product asks for it with
  `identical=False`, which is a statement rather than an omission.

`numeric_mode()` and `profile()` report what actually loaded, read back from
the binary's own compile-time answer, not from the environment variable. A
binary in the wrong directory is caught there and nowhere else.

WHAT THE PROFILE COVERS, AND WHERE THE MEASUREMENT STOPS
---------------------------------------------------------
The certified sweep is 62 shapes across eight execution plans, with launch
invariance, batch invariance and batch-composition invariance gated and six
sabotages shown to fail; the three-vendor card (Apple M4, NVIDIA H100, AMD
MI325X) is 60 stages, judged by `tools/e3_round_judge.sh`. `gemm/README.md`
carries that status and is the authority on it.

**This function accepts shapes outside that sweep, and 62 shapes is not all
shapes.** What holds outside it is CONSTRUCTION, not measurement: contract
section 6 makes the leaf partition a pure function of `k` and two profile
constants, and section 0.3 derives from that the statement that a cell's
arithmetic depends on `k` and the profile alone, not on `m`, not on `n` and
not on how many cells shared the launch. That is a strong argument and it is
not a measurement at your shape. Say so if you quote this module in a paper.

Two things the contract explicitly does NOT promise, both of which reach a
caller of this function:

- **NaN payload bits are not promised** (section 9.1). If your output can
  contain NaN, compare those cells as "is NaN", not by bits.
- **A downstream `min`, `max` or `argmin` over this output reintroduces order
  dependence** (section 9.2(e)), because `-0.0 == +0.0` compares equal. The
  profile guarantees the sign it hands you does not depend on the launch; it
  cannot stop you from creating an order dependence afterwards.
"""

from . import _backend

#: The profile family and the version, kept apart because the VERSION is the
#: part the contract makes load-bearing: "a bit-identity claim with no version
#: on it is a claim about whichever revision the reader happens to be
#: holding." The leaf rule (contract 7.1) and the fold topology (7.2) are what
#: the number is about; changing either creates v2 and does not amend v1.
PROFILE_FAMILY = "mojolearn.identical.gemm.fp32"
PROFILE_VERSION = 1
PROFILE = f"{PROFILE_FAMILY}.v{PROFILE_VERSION}"
# API-shell metadata only. Unknown or accidentally installed numerical versions
# still refuse; an experimental binary also needs its exact expected profile.
# This opt-in does not turn a source experiment into accepted identity evidence.
_EXPERIMENT_PROFILES = {
    2: "mojolearn.identical.gemm.fp32.i04-leaf64",
    3: "mojolearn.identical.gemm.fp32.ni08-leaf256",
}
_EXPECTED_PROFILE_ENV = "MOJOLEARN_EXPERIMENT_GEMM_PROFILE"

#: The two low-bit profiles (gemm/IDENTICAL_LOWBIT_CONTRACT.md,
#: lane/identical-lowbit-inference, 2026-09-17). Same version discipline.
LOWBIT_PROFILE_VERSION = 1
PROFILE_BF16 = f"mojolearn.identical.gemm.bf16f32.v{LOWBIT_PROFILE_VERSION}"
PROFILE_INT8 = f"mojolearn.identical.gemm.int8i32.v{LOWBIT_PROFILE_VERSION}"

#: The fifteen-bit profile (gemm/IDENTICAL_LOWBIT_CONTRACT.md section 6,
#: lane/lowbit-int15, 2026-09-29). Its own version, read back from the
#: binary on its own: a change to it makes v2 of it and of nothing else.
INT15_PROFILE_VERSION = 1
PROFILE_INT15 = f"mojolearn.identical.gemm.int15i64.v{INT15_PROFILE_VERSION}"
#: The largest contracted extent the profile accepts (contract clause W-4).
INT15_MAX_K = 65536

#: The three operations of contract section 0.1, and their `op` codes as
#: `gemm/host/gemm_oracle.mojo` defines them. `gemv` is `OP_NT` at
#: `n == 1` and is NOT a fourth operation.
OP_NN = 0
OP_NT = 1
OP_TN = 2

_MODULE_NAME = "_mojolearn_linalg"
_BUILD_SCRIPT = "bindings/build_linalg.sh"
_binding_cache = None
_mode_cache = None
_profile_cache = None


def _load():
    """The linalg extension for the tier this process SELECTED, through
    `_backend.binding`: the one choke point that refuses an identical-only
    lane by name under a lower tier, loads the set the tier and vendor axes
    name, and cross-checks the binary's compiled tier. `numeric_mode()`
    below adds the profile-version check on top.

    DEVIATION 912 gave this module a private by-path loader because
    `_backend._MODULES` did not list `_mojolearn_linalg` then. It does now,
    and since DEVIATION 2490 (2026-09-10) this binding exists in the
    identical tier alone, so under `fast` this raises the
    identical-only refusal before `require_identical` ever runs. A missing
    binary still raises HERE, on first use, rather than at import.
    """
    global _binding_cache
    if _binding_cache is None:
        _binding_cache = _backend.binding(_MODULE_NAME)
    return _binding_cache


def numeric_mode():
    """The numeric mode of the linalg extension this process loaded.

    Returns 'identical' or 'fast', read back from the loaded binary
    itself rather than from the environment, and checked against the directory it was
    loaded from and the binary's profile version.

    Returns
    -------
    str

    Raises
    ------
    RuntimeError
        When the binary is in the wrong directory, its profile version is unknown, or
        the extension is stale.
    """
    return _NATIVE(None, "family_lin_numeric_mode", (), _NATIVE_CONTEXT)


def profile():
    """Describe the matrix-product profile this process loaded, as a dict.

    Keys include ``profile`` (the profile name, for example
    ``'mojolearn.identical.gemm.fp32.v1'``), ``profile_version``, ``numeric_mode``,
    ``identity_claimed``, ``dtype``, ``ops`` and ``binary`` (the loaded file). Quote the
    profile name with any result you publish.

    ``identity_claimed`` is True only when the identical build is loaded; in any other
    mode the remaining fields describe the computation but guarantee nothing about
    the bits.

    Returns
    -------
    dict
    """
    return _NATIVE(None, "family_lin_profile", (), _NATIVE_CONTEXT)


def require_identical():
    """Raise `RuntimeError` unless this process loaded the identical build.

    Call it once at start-up when your program depends on bit-identical results, so a
    wrong build fails immediately rather than at the first product. `matmul` calls it
    for you unless you pass ``identical=False``.
    """
    return _NATIVE(None, "family_lin_require_identical", (), _NATIVE_CONTEXT)


# The op mapping, contract section 0.1, written out once. `transpose_a` and
# `transpose_b` describe the operand ARRAYS the caller passes, so
# `transpose_a=True` means "the array `a` is `k x m` and the left operand is
# its transpose", which is exactly `OP_TN`.
#
#   transpose_a  transpose_b   op       C = ...      a.shape   b.shape
#   False        False         OP_NN    a @ b        (m, k)    (k, n)
#   False        True          OP_NT    a @ b.T      (m, k)    (n, k)
#   True         False         OP_TN    a.T @ b      (k, m)    (k, n)
#   True         True          REFUSED  -- see below
#
# The operand refusals (float32 only, refused by name and never cast; 2-D;
# no empty operand; a layout copy at most) are
# bindings/linalg_ops_lowbit_door.mojo `lin_operand`; the Python `_operand`,
# `_lowbit_binding`, `_int8_operand` and `_out_or_new` that duplicated
# `lin_operand`, `lin_lowbit`, `_lin_int8_operand` and `lin_out` are deleted
# (lane py-classical-linalg, 2026-11-14).


# Arithmetic (contract gemm/IDENTICAL_FP32_CONTRACT.md; oracle gemm/host/gemm_oracle.mojo::gemm_oracle):
# leaves of contract_leaf_size(k) accumulated serially ascending with FMA and flush-to-zero at
# every seam, folded by a fixed balanced tree (adjacent pairing, carried odd tail). Identity
# outside the certified sweep (gemm/README.md) rests on construction (contract sections 6, 0.3).
# NaN payloads: contract 9.1; downstream min/max order: 9.2(e). Both-transposes refusal:
# contract section 0.1 (DEVIATION 913); gemv is OP_NT at n == 1. out widened to the buffer
# protocol by DEVIATION 2401; operands by DEVIATION 2400.
def matmul(a, b, *, transpose_a=False, transpose_b=False, out=None,
           identical=True, device=None):
    """Float32 matrix product ``op(a) @ op(b)`` with the same bits on Apple, NVIDIA and AMD.

    Computes under the profile ``mojolearn.identical.gemm.fp32.v1``. Each output cell
    accumulates its `k` products in a fixed order that depends only on the input bits,
    `k` and the profile: not on `m`, `n`, the launch geometry, the batch or the vendor.
    The order is chosen for reproducibility, not accuracy, so the result does not
    match NumPy's ``a @ b`` bit for bit.

    Parameters
    ----------
    a, b : float32 buffer, 2-D
        Any object exporting a 2-D float32 buffer: a NumPy array, an
        ``array.array('f')``, a `mojolearn.Array`, and so on. NumPy is not required.
        Other dtypes raise `TypeError` rather than being cast. Non-contiguous input is
        copied; C-contiguous input is used without a copy.
    transpose_a, transpose_b : bool, default False
        Whether the stored array is the transpose of the operand. Three combinations
        are supported:

        ===========  ===========  ===========  ========  ========
        transpose_a  transpose_b  C            a.shape   b.shape
        ===========  ===========  ===========  ========  ========
        False        False        ``a @ b``    (m, k)    (k, n)
        False        True         ``a @ b.T``  (m, k)    (n, k)
        True         False        ``a.T @ b``  (k, m)    (k, n)
        ===========  ===========  ===========  ========  ========

        Both True raises `ValueError`; compute ``(b @ a).T`` instead, for example
        ``np.ascontiguousarray(np.asarray(matmul(b, a)).T)``.
    out : writable float32 buffer, optional
        Destination, C-contiguous with shape (m, n). A new `mojolearn.Array` is
        allocated when None.
    identical : bool, default True
        Require the identical build: raises `RuntimeError` when another build is
        loaded. False uses whichever build is loaded, with no identity guarantee.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on
        the CPU and 'gpu' requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    mojolearn.Array or out
        The (m, n) float32 result; ``numpy.asarray`` on it is zero-copy. When `out` is
        given, that same object is returned.

    Raises
    ------
    ValueError
        Both transpose flags set, mismatched contracted extents, or a wrong `out`
        shape or layout.
    TypeError
        A non-float32 operand or `out`.

    Notes
    -----
    Compare NaN cells with "is NaN", not by bits: NaN payloads are not guaranteed.
    A `min`, `max` or `argmin` you take over the output can depend on order, because
    ``-0.0 == +0.0``; make such reductions order-independent yourself.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import linalg
    >>> a = np.random.default_rng(0).random((128, 64), dtype=np.float32)
    >>> b = np.random.default_rng(1).random((32, 64), dtype=np.float32)
    >>> c = np.asarray(linalg.matmul(a, b, transpose_b=True))
    """
    return _NATIVE(None, "family_lin_matmul", (None, a, b, transpose_a, transpose_b, out, identical, device), _NATIVE_CONTEXT)


# ===========================================================================
# THE LOW-BIT PROFILES (lane/identical-lowbit-inference, 2026-09-17)
# gemm/IDENTICAL_LOWBIT_CONTRACT.md. Every function below refuses a lower
# tier the way `matmul` does, reads back the profile version from the
# binary, and passes addresses plus one `params` list whose order is written
# out in the same words in `bindings/_mojolearn_linalg.mojo`.
# ===========================================================================


# Contract gemm/IDENTICAL_LOWBIT_CONTRACT.md L-2 (from_bf16: L-1; int8: L-3, L-4, L-6; int15: W-1..W-4).
def to_bf16(x, *, device=None):
    """Convert float32 to bfloat16 bits.

    Subnormals are flushed, then each value is rounded to nearest even. Returns a
    uint16 `mojolearn.Array` of the same shape, the input format of `matmul_bf16`.

    Parameters
    ----------
    x : float32 buffer
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on
        the CPU and 'gpu' requires a GPU installation. Other values raise ValueError.
    """
    return _NATIVE(None, "family_lin_to_bf16", (None, x, device), _NATIVE_CONTEXT)


def from_bf16(bits, *, device=None):
    """Convert bfloat16 bits (a uint16 buffer) to float32, exactly.

    Returns a float32 `mojolearn.Array` of the same shape.

    Parameters
    ----------
    bits : uint16 buffer
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on
        the CPU and 'gpu' requires a GPU installation. Other values raise ValueError.
    """
    return _NATIVE(None, "family_lin_from_bf16", (None, bits, device), _NATIVE_CONTEXT)


def from_f16(bits, *, device=None):
    """IEEE float16 bits (a `'<u2'` or `'<f2'` buffer) to float32, exact, by
    bit construction (`gemm/contract.mojo::f16_bits_to_f32`): on the GPU on
    a GPU install, the linalg host binding on a CPU-only one. A float32
    `mojolearn.Array` of the same shape.

    Parameters
    ----------
    bits : uint16 or float16 buffer
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on
        the CPU and 'gpu' requires a GPU installation. Other values raise ValueError.
    """
    return _NATIVE(None, "family_lin_from_f16", (None, bits, device), _NATIVE_CONTEXT)


def quantize_int8(x, *, device=None):
    """Quantize a 2-D float32 matrix to int8 codes with one power-of-two exponent per row.

    Parameters
    ----------
    x : float32 buffer, 2-D
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on
        the CPU and 'gpu' requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    codes : mojolearn.Array of int8
        The shape of `x`.
    exponents : mojolearn.Array of int32
        One per row; ``row = codes * 2**exponent``.
    """
    return _NATIVE(None, "family_lin_quantize_int8", (None, x, device), _NATIVE_CONTEXT)


def dequantize_int8(codes, exponents, *, device=None):
    """Recover float32 values ``codes * 2**exponents[row]`` exactly from `quantize_int8` output.

    Parameters
    ----------
    codes, exponents : int8 and int32 buffers
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on
        the CPU and 'gpu' requires a GPU installation. Other values raise ValueError.
    """
    return _NATIVE(None, "family_lin_dequantize_int8", (None, codes, exponents, device), _NATIVE_CONTEXT)


def matmul_bf16(a, b, *, transpose_a=False, transpose_b=False, out=None, device=None):
    """Matrix product with bfloat16 operands, under the profile ``mojolearn.identical.gemm.bf16f32.v1``.

    `b` is bfloat16 bits (a uint16 buffer from `to_bf16`); `a` is float32 or bfloat16
    bits too. The output is float32: the operands are widened exactly and multiplied
    with `matmul`'s arithmetic, so ``matmul(from_bf16(a_bits), from_bf16(b_bits))``
    gives the same bits. `transpose_a`, `transpose_b` and `out` behave as in `matmul`.
    Requires the identical build.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on
        the CPU and 'gpu' requires a GPU installation. Other values raise ValueError.
    """
    return _NATIVE(None, "family_lin_matmul_bf16", (None, a, b, transpose_a, transpose_b, out, device), _NATIVE_CONTEXT)


def matmul_int8(a, b, *, out=None, device=None):
    """Matrix product ``a @ b.T`` with int8 operands, under the profile ``mojolearn.identical.gemm.int8i32.v1``.

    Each of `a` (m, k) and `b` (n, k) is either a float32 matrix, quantized by the
    profile's rule, or a ``(codes, exponents)`` pair from `quantize_int8`. The output
    is float32: the exact int32 sum of the code products, scaled by a power of two.
    It is the product of the rounded operands, not the float32 product. `out` behaves
    as in `matmul`. Requires the identical build.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on
        the CPU and 'gpu' requires a GPU installation. Other values raise ValueError.
    """
    return _NATIVE(None, "family_lin_matmul_int8", (None, a, b, out, device), _NATIVE_CONTEXT)


# ===========================================================================
# THE FIFTEEN-BIT PROFILE (lane/lowbit-int15, 2026-09-29)
# gemm/IDENTICAL_LOWBIT_CONTRACT.md section 6. An operand is THREE arrays:
# its two int8 planes `hi` and `lo` (code = hi * 128 + lo, `lo` in
# [0, 127], `hi` in [-128, 127]) and one int32 exponent per row. The planes
# are what the product reads on every vendor, and what a weight is kept as.
# ===========================================================================


def quantize_int15(x, *, device=None):
    """Quantize a 2-D float32 matrix to fifteen-bit codes stored as two int8 planes.

    Per row, ``e = floor(log2(absmax)) - 13`` so the largest magnitude lands in
    [8192, 16384); each code is ``clamp(round_half_even(x * 2**-e), -16383, 16383)``,
    split as ``hi = code >> 7`` and ``lo = code & 127`` so ``code = hi * 128 + lo``.
    The same planes and exponents on every vendor.

    Parameters
    ----------
    x : float32 buffer, 2-D
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on
        the CPU and 'gpu' requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    hi, lo : mojolearn.Array of int8
        The shape of `x`.
    exponents : mojolearn.Array of int32
        One per row.
    """
    return _NATIVE(None, "family_lin_quantize_int15", (None, x, device), _NATIVE_CONTEXT)


def dequantize_int15(hi, lo, exponents, *, device=None):
    """Recover float32 values ``(hi * 128 + lo) * 2**exponents[row]`` from `quantize_int15` output.

    Parameters
    ----------
    hi, lo, exponents : int8, int8 and int32 buffers
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on
        the CPU and 'gpu' requires a GPU installation. Other values raise ValueError.
    """
    return _NATIVE(None, "family_lin_dequantize_int15", (None, hi, lo, exponents, device), _NATIVE_CONTEXT)


def matmul_int15(a, b, *, out=None, device=None):
    """Matrix product ``a @ b.T`` with fifteen-bit operands, under the profile ``mojolearn.identical.gemm.int15i64.v1``.

    Each of `a` (m, k) and `b` (n, k) is either a float32 matrix, quantized by the
    profile's rule, or a ``(hi, lo, exponents)`` triple from `quantize_int15`. The
    output is float32: the exact integer sum of the code products, rounded to
    nearest even and scaled by a power of two. It is the product of the rounded
    operands, not the float32 product. `k` may be at most 65536 (`INT15_MAX_K`);
    larger values raise `ValueError`. `out` behaves as in `matmul`. Requires the
    identical build.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on
        the CPU and 'gpu' requires a GPU installation. Other values raise ValueError.
    """
    return _NATIVE(None, "family_lin_matmul_int15", (None, a, b, out, device), _NATIVE_CONTEXT)


# ===========================================================================
# THE THREE DECOMPOSITIONS UNDER THEIR OWN NAMES (lane/linalg-public,
# 2026-09-19)
#
# `PCA`, `TruncatedSVD`, `Nystroem`, `SpectralClustering`, `KernelRidge` and
# the ARIMA least squares have run a Householder QR, a one-sided Jacobi SVD
# and a symmetric Jacobi eigensolver for months, each gated and sabotaged as
# somebody's internal step. A caller who wanted the decomposition itself had
# no way to ask. These three doors are that ask, and nothing more: the
# arithmetic is `decomposition/host/linalg_public.mojo`, which adds none of
# its own on top of the shipping oracles.
#
# THE DEVICE ON A GPU BOX, THE HOST ON A CPU-ONLY ONE, ONE SET OF NAMES.
#
# THIS PARAGRAPH REPLACES A WRONG ONE (2026-09-19). Until this edit these
# three called `_mojolearn_linalg_host` UNCONDITIONALLY, on a GPU box
# included, and the comment here said that was deliberate "because there is
# no one-shot device door for them yet, and inventing one here would be a
# second way to run the same arithmetic". The first half described a missing
# file rather than a decision; the second half was backwards. What it cost
# is exact and was measured the same day: a Metal round recorded the vendor
# `arm64`, because the host binding is what served it. A decomposition that
# only ever runs on the host can never have a GPU column, can never be held
# against another vendor, and so cannot take part in the only claim this
# library makes. THIS IS A GPU-FIRST LIBRARY AND THESE ARE NOW GPU DOORS.
#
# `_door()` picks the binding the way `_cholesky_impl.py`'s does:
#
#     a GPU install   `_mojolearn_linalg`       the device kernels
#                                               (decomposition/
#                                               linalg_public_device.mojo)
#     a CPU-only one  `_mojolearn_linalg_host`  the host oracles
#                                               (decomposition/host/
#                                               linalg_public.mojo)
#
# SAME NAMES, SAME ADDRESS AND PARAM CONTRACTS, SAME ANSWER. The two routes
# run the same arithmetic reached two ways -- the host oracles are the
# serial replay of exactly these kernels -- and the ordering they read is
# ONE function (`eigh_ascending`, `svdvals_descending`), not a copy each.
# That is what makes "the device and the host agree bit for bit" a
# statement a run can check rather than a hope.
#
# `HostQR`-style second names do not exist and should not: a caller who
# wants the host route on a GPU box is asking for the device/host
# comparison, which is a verification job and loads `_mojolearn_linalg_host`
# itself (`_backend.load_host_module`, the verification side); this module
# never loads a host binding (cpu-gpu-cleanup c-linear, 2026-10-02).


def _door():
    """The module that serves `qr_r`, `eigh` and `svdvals` for THIS install:
    `_backend.binding`, which is the device binding where there is a GPU and,
    on a CPU-only install, the host binding `_select_cpu_only` installed
    under the canonical name (`_mojolearn_linalg_host`, host_surface's
    linalg family). Chosen by ROUTE, never probed.

    The device binding is IDENTICAL-only (`_backend._IDENTICAL_ONLY`), so
    `numeric_mode='fast'` on a GPU box is refused here by name rather than
    quietly answered by the host. Before 2026-09-19 it was quietly answered
    by the host, which is the behaviour this door exists to end.
    """
    return _load()


# TOMBSTONE: MOJOLEARN_QR_FAST_DEV / MOJOLEARN_SVD_FAST_CHOLQR deleted 2026-10-09 on lane/owed-deletions-D1 took their
# only caller-facing helper, `_fast_apple_kit`; code recoverable at b639a2bd2.


class QRResult(tuple):
    """numpy's `QRResult(Q, R)` named tuple: unpacks as (Q, R)."""
    __slots__ = ()

    def __new__(cls, Q, R):
        return _NATIVE(None, "family_lin_result_new", (cls, (Q, R)), _NATIVE_CONTEXT)

    @property
    def Q(self):
        return _NATIVE(None, "family_lin_result_item", (self, 0), _NATIVE_CONTEXT)

    @property
    def R(self):
        return _NATIVE(None, "family_lin_result_item", (self, 1), _NATIVE_CONTEXT)


class SVDResult(tuple):
    """numpy's `SVDResult(U, S, Vh)` named tuple: unpacks as (U, S, Vh)."""
    __slots__ = ()

    def __new__(cls, U, S, Vh):
        return _NATIVE(None, "family_lin_result_new", (cls, (U, S, Vh)), _NATIVE_CONTEXT)

    @property
    def U(self):
        return _NATIVE(None, "family_lin_result_item", (self, 0), _NATIVE_CONTEXT)

    @property
    def S(self):
        return _NATIVE(None, "family_lin_result_item", (self, 1), _NATIVE_CONTEXT)

    @property
    def Vh(self):
        return _NATIVE(None, "family_lin_result_item", (self, 2), _NATIVE_CONTEXT)


# ===========================================================================
# THE BLOCKED TSQR (lane neural-pass140, 2026-10-02): x_decomp/tsqr_core.mojo
# (the order), x_decomp/tsqr_device.mojo (the kernels), x_decomp/
# tsqr_host.mojo (their host replay, the whole route on a CPU-only install).
#
# A tall matrix (rows >= cols, cols <= _TS_MAX_N) is cut into blocks of 4096
# rows, each block factored by panel-blocked Householder reflectors in its
# own threadgroup, the block R factors combined in a fixed binary tree; Q is
# never formed by itself: `x_decomp_tsqr_q` applies the kept reflectors to a
# small n x k C (the tree top down, then every block), so `qr` asks for
# Q diag(+-1) and `svd` for Q U_R in ONE pass over the rows. No Gram matrix
# anywhere. It replaced (as the default; MOJOLEARN_LINALG_TSQR=0 keeps the
# old device routes for the A/B) geqrf + orgqr (`qr` 'reduced': one dependent
# chain of m multiply-adds per column per step) and `_svd_tall` on the whole
# matrix (a 64-slice QR, then two more for U's orthonormalization): at
# 1,000,000 x 220 on the L40S, 8.4 s and 15.1 s.
#
# SEMANTICS. `qr(mode='reduced')`: R's diagonal is NON-NEGATIVE (each row of R
# whose diagonal came out negative is negated, and Q's column with it: an
# exact sign flip). With a full-rank A that is THE QR factorization, a
# function of A alone; LAPACK's signs (numpy's) come out of its own
# reflector sequence and differ row by row; neither promises more than
# A = Q R with Q orthonormal and R upper triangular. A zero diagonal (a
# dependent column, DEVIATION 588) stays zero. `svd(full_matrices=False)`:
# S and V from the SVD of R (`_svd_tall` on the n x n R: the QR + one-sided
# Jacobi and U_R's orthonormalization), U = Q U_R; the signs are the
# Jacobi's as before.
# ===========================================================================

#: x_decomp/tsqr_core.mojo TS_MAX_N: the widest matrix the TSQR takes
_TS_MAX_N = 512


# TOMBSTONE: MOJOLEARN_TSVD_FAST_CHOLQR3 (DROPPED-slower) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
# Tried: _tsvd_cholqr_r (the binding's x_decomp_tsvd_cholqr_r, None when absent).
# Restore: git apply experiments/removed/MOJOLEARN_TSVD_FAST_CHOLQR3.patch; record in docs/TOMBSTONES.md.


# TruncatedSVD's TSVD_QFIX route (`_tsvd_tsqr_components`) runs in x_decomp/tsvd_owner.mojo
# (`x_decomp_tsvd_tsqr`, called by bindings/tsvd_native_door.mojo), lane mca2-decomp-a 2026-10-22.


# mode 'reduced'/'complete'/'raw': LAPACK geqrf with reflectors kept, dlarfg's sign convention,
# orgqr for Q (DEVIATION 5320). 'reduced' of a tall matrix with N <= 512 uses the blocked TSQR
# (`_qr_tsqr`, R's diagonal non-negative; MOJOLEARN_LINALG_TSQR=0 keeps geqrf + orgqr).
# 'r' (M >= N) is the TSQR route, never forms Q; its R agrees with 'reduced''s to float32
# rounding but not bit for bit (different tree), and rows may differ in sign. A wide input's R
# is geqrf's. Kernel: core/householder_qr.mojo::qr_factor via
# decomposition/linalg_public_device.mojo, host replay on CPU-only installs.
def qr(a, mode="r", *, device=None):
    """QR decomposition, as `numpy.linalg.qr`.

    Parameters
    ----------
    a : float32 buffer, shape (M, N)
        Non-float32 input raises `TypeError` rather than being cast.
    mode : {'r', 'reduced', 'complete', 'raw'}, default 'r'
        Unlike NumPy, the default is 'r' (R only); pass ``mode='reduced'`` for NumPy's
        default ``(Q, R)``. 'reduced' returns Q (M, K) and R (K, N), 'complete' Q (M, M)
        and R (M, N), 'raw' h (N, M) and tau (K,), with K = min(M, N), following
        LAPACK's conventions. Any other mode raises `ValueError`.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on
        the CPU and 'gpu' requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    R : mojolearn.Array, shape (N, N), for mode='r'
        Upper triangular, with ``R.T @ R`` equal to ``a.T @ a`` to float32 rounding.
        For M >= N its rows can differ in sign from ``qr(a, mode='reduced')[1]``.
    (Q, R) or (h, tau)
        For the other modes.

    Notes
    -----
    Runs on the device on a GPU install and on the host binding on a CPU-only install,
    with the same bits.
    """
    return _NATIVE(None, "family_lin_qr", (a, mode, device), _NATIVE_CONTEXT)


# x_decomp's round-robin Jacobi (eigh_par_* kernels) + sign_flip_kernel (PCA's host_sign_flip
# rule) on the device; host replay on CPU-only installs. Unconverged -> RuntimeError (DEVIATION
# 590); a kernel that never ran is reported separately. decomposition/host/linalg_public.mojo
# derives the ascending order from PCA's descending one.
def eigh(a, UPLO="L", *, device=None):
    """Eigenvalues and eigenvectors of a symmetric matrix, as `numpy.linalg.eigh`.

    Parameters
    ----------
    a : float32 buffer, shape (N, N)
        Read as symmetric from one triangle; the other is never read. A non-square
        matrix raises `ValueError`.
    UPLO : {'L', 'U'}, default 'L'
        Which triangle to read.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on
        the CPU and 'gpu' requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    w : mojolearn.Array, shape (N,)
        Eigenvalues in ascending order.
    v : mojolearn.Array, shape (N, N)
        ``v[:, i]`` is the unit eigenvector of ``w[i]``. Each vector's sign is fixed
        by a deterministic rule, so the result depends only on the matrix.

    Raises
    ------
    RuntimeError
        When the Jacobi iteration does not converge, or the device kernel did not run.

    Notes
    -----
    Uses a round-robin Jacobi method, on the device on a GPU install and on the host
    binding on a CPU-only install, with the same bits.
    """
    return _NATIVE(None, "family_lin_eigh", (a, UPLO, device), _NATIVE_CONTEXT)


# Route: PCA(svd_solver='full') without centering: Householder QR, then one-sided Jacobi SVD of R.
def svdvals(a, *, device=None):
    """Singular values in descending order, as `numpy.linalg.svdvals`.

    Computed as the singular values of R from a Householder QR of `a`, which equal
    those of `a`; a wide matrix (M < N) is read through its transpose.

    Parameters
    ----------
    a : float32 buffer, shape (M, N)
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on
        the CPU and 'gpu' requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    mojolearn.Array, shape (min(M, N),)
    """
    return _NATIVE(None, "family_lin_svdvals", (a, device), _NATIVE_CONTEXT)


#: A singular value at most this fraction of the largest (and exactly zero
#: ones) has its U column taken from the orthogonal complement instead of
#: A v / s, which would divide rounding noise (numpy's gesdd returns SOME
#: orthonormal basis of that null space too).
_SVD_NULL_RTOL = 2.0 ** -20
_SVD_NULL_RTOL_MODULE = _SVD_NULL_RTOL


# TOMBSTONE: MOJOLEARN_SVD_QFIX (DROPPED-slower) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
# Tried: _SVD_QFIX_NULL_RTOL = 2^-40, the TSQR route's U_R null cut.
# Restore: git apply experiments/removed/MOJOLEARN_SVD_QFIX.patch; record in docs/TOMBSTONES.md.


# TOMBSTONE: `_svd_tall` (the Python tall SVD on the decomp kit, lstsq's and
# LinearRegression's TSQR solve) and its `_svd_stage_timer` deleted 2026-11-11 by
# lane pyout-decomp-linalg: no caller remained; the native twin is
# bindings/decomp_kit_native_door.mojo `svd_tall` (lstsq) and bindings/linalg_ops_decomp_door.mojo.
# Code recoverable at 6f82d0255d.


# Householder QR + one-sided Jacobi SVD of R give S and V; U[:, j] = A v_j / s_j; null directions
# (s_j <= 2^-20 s_0) and the extra full_matrices columns come from the complete Q of the
# Householder QR of the found columns (geqrf + orgqr, DEVIATION 5320). Wide A: transposed
# problem (U = V', Vh = U'^T). hermitian: S = |w| descending, U = v, Vh = (sign(w) v)^T.
# full_matrices=False of a tall A with N <= 512 uses the blocked TSQR (`_svd_tsqr`;
# MOJOLEARN_LINALG_TSQR=0 keeps the route above).
def svd(a, full_matrices=True, compute_uv=True, hermitian=False, *, device=None):
    """Singular value decomposition, as `numpy.linalg.svd`.

    Returns ``SVDResult(U, S, Vh)`` with `S` descending. The signs of the columns of
    `U` and `V` are deterministic but need not match LAPACK's (NumPy promises no sign
    either). ``compute_uv=False`` returns `svdvals`. ``hermitian=True`` goes through
    `eigh` (lower triangle) as NumPy does and needs a square matrix, otherwise
    `ValueError`.

    Parameters
    ----------
    a : float32 buffer, shape (M, N)
    full_matrices : bool, default True
        Return U (M, M) and Vh (N, N) instead of the reduced shapes.
    compute_uv : bool, default True
        Return U and Vh as well as S.
    hermitian : bool, default False
        Treat `a` as symmetric.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on
        the CPU and 'gpu' requires a GPU installation. Other values raise ValueError.

    Returns
    -------
    SVDResult or mojolearn.Array
    """
    return _NATIVE(None, "family_lin_svd", (a, full_matrices, compute_uv, hermitian, device), _NATIVE_CONTEXT)


# The compiled owner of this module's public functions
# (bindings/linalg_ops_native_unpack.mojo), connected once at import: each public
# function is one native call; that boundary admits the connected binding.
from . import _native_family_bridge  # noqa: E402
_NATIVE, _NATIVE_CONTEXT = _native_family_bridge.connect("linalg")  # the linalg door (lane family-door-1)
_native_family_bridge.tables(
    family_lin_state=globals(),
    family_lin_result_schemas={
        QRResult: (QRResult.__mro__, dict(vars(QRResult)), 2),
        SVDResult: (SVDResult.__mro__, dict(vars(SVDResult)), 3),
    },
)


def _connect_native_linalg():
    # glue: connect selected-mode images once; all public admission and binding
    # replacement checks happen in the shared native provider boundary.
    # The decomposition kit `_mojolearn_x_decomp` (and its CPU image) that `qr`,
    # `eigh`, `svdvals` and `svd` run on (bindings/linalg_ops_decomp_door.mojo
    # `_lin_xd`) is connected by the public module's import, `linalg.py`, the
    # only package path to those four names (lane select-jump-2, 2026-11-28).
    # Connected here, every importer of this module for the GEMM and the
    # low-bit codecs alone (lowbit.py, _mlp_impl.py, models/safetensors.py,
    # linalg_fast.py: every neural and sequence model) loaded the two
    # decomposition images at import and was charged the decomp family.
    _backend.default_mode()
    _native_family_bridge.connect_bindings(_MODULE_NAME)
    records = _native_family_bridge.shared_context()['family_binding_connections'][_MODULE_NAME]
    return {mode: record[0] for mode, record in records.items()}  # glue: fixed import-time mode records


_native_connected_bindings = _connect_native_linalg()
