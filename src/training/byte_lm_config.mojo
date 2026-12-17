# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Host-only shape and registry for the configured decoder language model."""
# TOMBSTONE: MOJOLEARN_IDN_CHUNKED_LM_HEAD_V2 (default-construct the chunked head, opt-in arm superseded; owner
# elsewhere) folded to False 2026-11-15 by lane/expdel2-31-neural; code recoverable at 3fba220d74.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_CHUNKED_LM_HEAD_V2.expdel2-31-neural.patch
from gemm.contract import CONTRACT_K_LEAF_MIN

from training.neural_arithmetic_profile import neural_arithmetic_suffix
from training.byte_lm_afn import BYTE_LM_FAST_APPLE

# TOMBSTONE: MOJOLEARN_BYTE_LM_PROGRAM_STEP (the trainer's captured program on every column, lane x7's B arm;
# opt-in, its NV + AMD A/B owed and never run) deleted 2026-11-15 by lane/expdel2-31-neural; code recoverable at
# f0bffede56. The hand step (GPU columns) and the composed host step (CPU column) are the only training steps.
# Restore: git apply experiments/removed/MOJOLEARN_BYTE_LM_PROGRAM_STEP.patch
# TOMBSTONE: MOJOLEARN_BYTE_LM_PROGRAM_STEP (decided B arm, lane x7's program step on every column; L40S ba08dac006 lm-train-step bytes 35.71 -> 48.52 ms, B 1.36x slower; training/byte_lm_program.mojo and training/byte_lm_host_program.mojo deleted with it) deleted 2026-11-17 by lane/fb12-loser-arms; code recoverable at 2203db7094.
# Restore: git apply experiments/removed/MOJOLEARN_BYTE_LM_PROGRAM_STEP.fb12-loser-arms.patch; record in docs/TOMBSTONES.md.

comptime BYTE_CONFIG_LIMIT = 2147483647
comptime BYTE_DEFAULT_PROFILE = "mojolearn.byte-lm.b2-l32-d32-h4-kv2-ff64-v256-blocks2.fp32.v1"

comptime BYTE_MAX_ABS_POSITION = 8192
"""Contract section 3 and DEVIATION 812: the Cody-Waite domain of
`_cephes_sincosf_core`, shared by `portable_sinf` and `portable_cosf`.

NOT A TABLE SIZE. Nothing is tabulated at 8192 entries; this is the largest
absolute position whose sine and cosine the portable kernels can argument-reduce
without losing the bits that identity depends on. The guard below used to call
it a "RoPE table limit", which sent readers hunting for a table that is not the
constraint. The genuine table bounds live elsewhere and are a different check:
`byte_lm_host.mojo` and `byte_lm_host_kernels.mojo` refuse a length past the
rotary table the RUNNING model was actually built for, which is a configured
size, not this ceiling.

Duplicated deliberately rather than imported from
`transformer/impl/llama/modeling_llama.mojo`, whose `MAX_ABS_POSITION` is the
same 8192: that module carries GPU imports and this one is host-only by
contract. `transformer/checks/transformer_fixture.mojo` duplicates it for the
same reason. STRICTLY GREATER THAN refuses, so a length of exactly 8192 is
legal, matching llama."""


def _byte_product(a: Int, b: Int) raises -> Int:
    if a < 0 or b < 0 or (b > 0 and a > BYTE_CONFIG_LIMIT // b):
        raise Error("byte LM: shape product exceeds int32 indexing")
    return a * b


struct ByteConfig(Copyable, Movable):
    var batch: Int
    var length: Int
    var d_model: Int
    var n_heads: Int
    var n_kv: Int
    var head_dim: Int
    var intermediate: Int
    var n_layers: Int
    var vocab_size: Int
    var chunked_lm_head_v2: Bool

    def __init__(out self, batch: Int = 2, length: Int = 32,
                 d_model: Int = 32, n_heads: Int = 4, n_kv: Int = 2,
                 head_dim: Int = 8, intermediate: Int = 64,
                 n_layers: Int = 2, vocab_size: Int = 256,
                 chunked_lm_head_v2: Bool = False):
        self.batch = batch
        self.length = length
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.intermediate = intermediate
        self.n_layers = n_layers
        self.vocab_size = vocab_size
        self.chunked_lm_head_v2 = chunked_lm_head_v2

    def validate(self) raises:
        var fields: List[Int] = [self.batch, self.length, self.d_model,
            self.n_heads, self.n_kv, self.head_dim, self.intermediate, self.n_layers, self.vocab_size]
        for value in fields:
            if value <= 0 or value > 1048576:
                raise Error("byte LM: shape fields must be in [1,1048576]")
        if self.chunked_lm_head_v2 and self.vocab_size < 2:
            raise Error("byte LM: chunked head v2 requires vocabulary size >= 2")
        # fast-kernels (2026-12-07): a `fast` build off Apple runs the byte LM's identical-profile set, chunked head
        # v2 included (its kernels are mode-generic; OPT_NATIVE_LM_HEAD_* already run them in `fast`). The Apple
        # FAST set keeps the refusal: its own head arms were never read against chunked head v2.
        comptime if BYTE_LM_FAST_APPLE:
            if self.chunked_lm_head_v2:
                raise Error("byte LM: chunked head v2 is not in the Apple fast kernel set; use the identical library")
        if self.length > BYTE_MAX_ABS_POSITION:
            raise Error(
                String("byte LM: length ")
                + String(self.length)
                + " exceeds the absolute-position ceiling "
                + String(BYTE_MAX_ABS_POSITION)
                + " (the range on which the rotary sine and cosine are"
                + " exact); pass a shorter length"
            )
        if self.d_model != _byte_product(self.n_heads, self.head_dim):
            raise Error("byte LM: d_model must equal n_heads*head_dim")
        if self.n_heads % self.n_kv != 0:
            raise Error("byte LM: n_heads must be divisible by n_kv")
        if self.head_dim % 2 != 0:
            raise Error("byte LM: head_dim must be even")
        var m = _byte_product(self.batch, self.length)
        _ = _byte_product(self.batch, self.length + 1)
        _ = _byte_product(m, self.vocab_size)
        _ = _byte_product(m, self.d_model)
        _ = _byte_product(m, self.intermediate)
        _ = _byte_product(_byte_product(m, self.n_heads), self.length)
        _ = _byte_product(m, _byte_product(self.n_kv, self.head_dim))
        var total = 0
        for j in range(self.n_tensors()):
            var n = self._param_count(j)
            if total > BYTE_CONFIG_LIMIT - n:
                raise Error("byte LM: parameter registry exceeds int32 indexing")
            total += n

    def n_tensors(self) -> Int:
        return 2 + 9 * self.n_layers

    def _param_count(self, j: Int) raises -> Int:
        if j < 0 or j >= self.n_tensors():
            raise Error("byte LM: parameter index out of range")
        if j == 0 or j == self.n_tensors() - 1:
            return _byte_product(self.vocab_size, self.d_model)
        var local = (j - 1) % 9
        if local == 0 or local == 5:
            return self.d_model
        if local == 1 or local == 4:
            return _byte_product(self.d_model, self.d_model)
        if local == 2 or local == 3:
            return _byte_product(self.d_model, _byte_product(self.n_kv, self.head_dim))
        return _byte_product(self.d_model, self.intermediate)

    def param_count(self, j: Int) raises -> Int:
        self.validate()
        return self._param_count(j)

    def n_total(self) raises -> Int:
        self.validate()
        var total = 0
        for j in range(self.n_tensors()):
            total += self._param_count(j)
        return total

    def offsets(self) raises -> List[Int]:
        self.validate()
        var result: List[Int] = [0]
        var total = 0
        for j in range(self.n_tensors()):
            total += self._param_count(j)
            result.append(total)
        return result^

    def profile(self) raises -> String:
        self.validate()
        if (not self.chunked_lm_head_v2 and self.batch == 2 and self.length == 32 and self.d_model == 32
            and self.n_heads == 4 and self.n_kv == 2 and self.head_dim == 8
            and self.intermediate == 64 and self.n_layers == 2 and self.vocab_size == 256):
            return String(BYTE_DEFAULT_PROFILE) + byte_lm_arithmetic_suffix()
        var suffix = String("-v256-blocks2.fp32.v2")
        if self.n_layers != 2 or self.vocab_size != 256:
            suffix = String("-v") + String(self.vocab_size) + "-blocks" + String(self.n_layers) + ".fp32.v3"
        var head = String("-lmhead-chunk256-v2") if self.chunked_lm_head_v2 else String("")
        return (String("mojolearn.byte-lm.b") + String(self.batch)
            + "-l" + String(self.length) + "-d" + String(self.d_model)
            + "-h" + String(self.n_heads) + "-kv" + String(self.n_kv)
            + "-hd" + String(self.head_dim) + "-ff" + String(self.intermediate)
            + suffix + head + byte_lm_arithmetic_suffix())


def byte_lm_arithmetic_suffix() -> String:
    """Every arithmetic tag a byte-LM binary appends to its profile, built
    from the compile-time switches of THIS binary (lane
    bytelm-profile-harness, 2026-10-10).

    The bindings return this from `byte_lm_arithmetic_suffix` /
    `byte_lm_host_arithmetic_suffix`, and the Python loader
    (_byte_lm_impl._load, _byte_lm_host) accepts exactly
    base PROFILE + this suffix. Before, the bindings returned only
    `neural_arithmetic_suffix()` while `ByteConfig.profile()` also appended
    the CE token-tree, GEMM-leaf and online-tile32 attention tags, so a
    grid A/B arm built with MOJOLEARN_IDN_CE_TOKEN_FOLD=2 or
    MOJOLEARN_IDN_ATTN_SOFTMAX=2 (freeze 20261010, AMD CMD lines) was
    refused with "Byte-LM requires the exact native profile". (Both of those
    arms were deleted 2026-10-10 as A/B losers, so their tags are now always
    empty; see docs/TOMBSTONES.md.) The tags stay in the profile: an arm that
    changes bits must be carried by a checkpoint, and a binary without it
    must refuse it. What identifies the binary
    (base profile version, numeric mode, vendor) is still checked
    separately and still refuses a real mismatch.

    A bit-changing tag (the CE token-tree tag, while it existed) is appended
    for every shape, the chunked LM head included (it has its own V2 loss graph and never calls CE L12): the
    same rule as `neural_arithmetic_suffix`, where a graph the binary was
    built with belongs to the serialized arithmetic version even when one
    model does not use it. A no-argument suffix keeps the loader check
    shape-free."""
    # TOMBSTONE: MOJOLEARN_IDN_CE_TOKEN_FOLD=2 (noise) deleted 2026-10-10 by 3034789a2; code recoverable at ca25d9321.
    var loss_version = String("")
    # NI08/I04 are new GEMM graphs on every column. Keep checkpoint
    # identity distinct from leaf128 even when architecture is unchanged.
    var gemm_version = String("") if CONTRACT_K_LEAF_MIN == 128 else String("-gemm-leaf") + String(CONTRACT_K_LEAF_MIN)
    # TOMBSTONE: MOJOLEARN_IDN_ATTN_SOFTMAX=2 (slower) deleted 2026-10-10 by c1bf9d832; code recoverable at ca25d9321.
    var attention_version = String("")
    return neural_arithmetic_suffix() + loss_version + gemm_version + attention_version


# ---- the words and counts both columns share (audit w452a, 2026-12-17)

#: The target id a byte LM loss ignores (training/checks/loss_contract.mojo IGNORE_INDEX_DEFAULT, the causal LM's
#: own; written here so this host leaf imports no loss module).
comptime BYTE_LOSS_IGNORE = -100


def byte_loss_unignored(ids: List[Int32], batch: Int, length: Int) -> Int:
    """The targets of ids `[batch, length + 1]` (each row's positions 1..length) that are not BYTE_LOSS_IGNORE: the
    MEAN's divisor of the causal LM loss (training/checks/loss_contract.mojo `ce_divisor`, contract 5.5: a host
    integer), counted where both columns split the ids. 0: every target is ignored, and the loss is NaN on every
    column (PyTorch's answer; Andrew, 2026-12-17), published as the one NaN word (core/nan_canon.mojo). Admission of the
    caller's host ids, once per loss call, beside the copy that reads them (no device data)."""
    var count = 0
    for b in range(batch):  # cpu-route: admission of the caller's host ids (the CE's host count, contract 5.5)
        for t in range(1, length + 1):  # cpu-route: the row's targets (positions 1..length)
            if Int(ids[b * (length + 1) + t]) != BYTE_LOSS_IGNORE:
                count += 1
    return count


def byte_nonfinite_logit_text(i: Int) -> String:
    """The refusal of a non-finite logit, one text on every column and route (the GPU's device scan,
    training/byte_lm_logits.mojo `_raise_nonfinite_logit`; the CPU column's for_inference logits and next bytes,
    training/byte_lm_host_dispatch.mojo): `i` the first such logit's flat index."""
    return ("byte LM logits: non-finite logit at flat index " + String(i)
            + "; the training diverged: lower the learning rate or check the inputs")
