# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""x_decomp/seam_linalg.mojo IN A SPLIT BUILD (sub-lane split-stack-linalg, 2026-12-08; staged over it by
tools/ops/capi_split.py, overlay in tools/ops/capi_units.json): the same names, each answered by the linalg stack unit
(core/split_unit.mojo SPLIT_OP_SEAM; capi/split/unit_linalg.mojo answers with the direct reference or call). The
entries and words once per route or function plan, the PCA fits once per fit (the single form's note); the unit is
opened at its first use and kept, then each call is one acquire load and one indirect call. An entry answered here is
the linalg unit's own function: every later member call through the EntryRef the row builds goes straight into the
linalg unit, the same one indirect call as in the single library. The entry addresses are kept per section in the
process slot MojolearnSplitLinalgEntriesV2 (one unit call per table or word per process, then one acquire load). Imports none
of the stack's executors, tables or kernels."""
from std.atomic import Atomic, Ordering
from core.native_descriptor_abi import NativeDescriptorCall
from core.shared_slot import SharedSlot
from core.split_unit import split_unit_seam, SPLIT_SECTION, SPLIT_SECTIONS
from core.split_unit_names import SPLIT_UNIT_LINALG
from core.seam_ids_linalg import (
    SEAM_LINALG_ENTRY, SEAM_LINALG_WORD, SEAM_LINALG_PCA_RANDOMIZED_HOST, SEAM_LINALG_PCA_RANDOMIZED_DEVICE,
    LINALG_ENTRY_XD_TABLE, LINALG_ENTRY_XD_STORE, LINALG_ENTRY_TSVD_DECOMP, LINALG_ENTRY_IPCA, LINALG_ENTRY_NMF,
    LINALG_ENTRY_KPCA_EIGEN, LINALG_ENTRY_LINALG_NATIVE, LINALG_ENTRY_LINEAR_TSQR, LINALG_ENTRY_COUNT,
    LINALG_WORD_TSVD_DECOMP_CAPS, LINALG_WORD_TSVD_DECOMP_QFIX, LINALG_WORD_COUNT,
)


struct SplitLinalgEntries(Defaultable, Movable):
    """The linalg unit's entry tables, per section (one library kind: core/split_unit.mojo SPLIT_SECTION) and code:
    `entries[section * LINALG_ENTRY_COUNT + which]` the thin C function's address, 0 until the first answer (each
    word written once with a release store, read with an acquire load; two threads that race on the first answer
    write the same address). So an entry named again (a weight's quantizer at a model load, every construction's
    route) is one acquire load after the first, as the single library's direct reference costs nothing.
    audit2-seams (2026-12-09; V2): the capability words follow the entries, `entries[SPLIT_SECTIONS *
    LINALG_ENTRY_COUNT + section * LINALG_WORD_COUNT + which]` = (word << 1) | 1 (0: not asked), so a PCA /
    TruncatedSVD route reads them with one acquire load each (was one linalg unit call with two request lists each)."""
    var entries: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.entries = List[Int64](length=SPLIT_SECTIONS * (LINALG_ENTRY_COUNT + LINALG_WORD_COUNT), fill=Int64(0))


comptime _ENTRIES = SharedSlot[SplitLinalgEntries, "MojolearnSplitLinalgEntriesV2", 2]
comptime _WordPtr = MutPointer[Int64, MutUntrackedOrigin]


@always_inline
def _call_of(address: Int) -> NativeDescriptorCall:
    """The thin C function at `address` (the linalg unit's answer) as a NativeDescriptorCall (core/split_unit.mojo
    `_entry_of`'s form)."""
    var word = address
    var entry = UnsafePointer(to=word).bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry


def _entry(which: Int) raises -> NativeDescriptorCall:
    """Entry table `which` (core/seam_ids_linalg.mojo LINALG_ENTRY_*) of this column: the linalg unit's answer
    at the first use in the process, kept in the slot; afterwards one acquire load."""
    if which < 0 or which >= LINALG_ENTRY_COUNT:
        raise Error("RuntimeError: mojolearn core: no linalg entry table " + String(which))
    var slot = _ENTRIES.get_or_create_ptr()
    var word = rebind[_WordPtr](slot[].entries.unsafe_ptr()) + (SPLIT_SECTION * LINALG_ENTRY_COUNT + which)
    var found = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
    if found == 0:
        var address = 0
        var addresses: List[Int] = [Int(UnsafePointer(to=address))]
        var ints: List[Int] = [which]
        _ = split_unit_seam(SPLIT_UNIT_LINALG, SEAM_LINALG_ENTRY, addresses, ints^)
        found = address
        if found == 0:
            raise Error("RuntimeError: mojolearn core: the linalg unit answered no entry table " + String(which))
        Atomic.store[ordering=Ordering.RELEASE](word, Int64(found))
    return _call_of(found)


def _word(which: Int) raises -> Int:
    """Capability word `which` (LINALG_WORD_*) of this column: the linalg unit's answer at the first use in the
    process (a compile-time word of the unit), kept in the slot after the entries; afterwards one acquire load."""
    if which < 0 or which >= LINALG_WORD_COUNT:
        raise Error("RuntimeError: mojolearn core: no linalg capability word " + String(which))
    var slot = _ENTRIES.get_or_create_ptr()
    var word = rebind[_WordPtr](slot[].entries.unsafe_ptr()) + (
        SPLIT_SECTIONS * LINALG_ENTRY_COUNT + SPLIT_SECTION * LINALG_WORD_COUNT + which)
    var kept = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
    if kept != 0:
        return kept >> 1
    var value = 0
    var addresses: List[Int] = [Int(UnsafePointer(to=value))]
    var ints: List[Int] = [which]
    _ = split_unit_seam(SPLIT_UNIT_LINALG, SEAM_LINALG_WORD, addresses, ints^)
    var answer = value
    Atomic.store[ordering=Ordering.RELEASE](word, Int64((answer << 1) | 1))
    return answer


def seam_xd_table() raises -> NativeDescriptorCall:
    return _entry(LINALG_ENTRY_XD_TABLE)


def seam_xd_store() raises -> NativeDescriptorCall:
    return _entry(LINALG_ENTRY_XD_STORE)


def seam_tsvd_decomp() raises -> NativeDescriptorCall:
    return _entry(LINALG_ENTRY_TSVD_DECOMP)


def seam_tsvd_decomp_caps() raises -> Int:
    return _word(LINALG_WORD_TSVD_DECOMP_CAPS)


def seam_tsvd_decomp_qfix() raises -> Int:
    return _word(LINALG_WORD_TSVD_DECOMP_QFIX)


def seam_ipca() raises -> NativeDescriptorCall:
    return _entry(LINALG_ENTRY_IPCA)


def seam_nmf() raises -> NativeDescriptorCall:
    return _entry(LINALG_ENTRY_NMF)


def seam_kpca_eigen() raises -> NativeDescriptorCall:
    return _entry(LINALG_ENTRY_KPCA_EIGEN)


def seam_linalg_native() raises -> NativeDescriptorCall:
    return _entry(LINALG_ENTRY_LINALG_NATIVE)


def seam_linear_tsqr() raises -> NativeDescriptorCall:
    return _entry(LINALG_ENTRY_LINEAR_TSQR)


def seam_pca_randomized_fit_host(
    x: Int, components_out: Int, mean_out: Int, variance_out: Int, ratio_out: Int, singular_out: Int,
    rows: Int, cols: Int, components: Int, oversamples: Int, iterations: Int, auto_iterations: Bool, seed: Int,
    finite_word: Int, normalizer: Int,
) raises -> Float64:
    var noise = Float64(0.0)
    var addresses: List[Int] = [Int(UnsafePointer(to=noise))]
    var ints: List[Int] = [x, components_out, mean_out, variance_out, ratio_out, singular_out, rows, cols, components,
                           oversamples, iterations, 1 if auto_iterations else 0, seed, finite_word, normalizer]
    _ = split_unit_seam(SPLIT_UNIT_LINALG, SEAM_LINALG_PCA_RANDOMIZED_HOST, addresses, ints^)
    var answer = noise
    return answer


def seam_pca_randomized_fit_device(
    x: Int, components_out: Int, mean_out: Int, variance_out: Int, ratio_out: Int, singular_out: Int,
    rows: Int, cols: Int, components: Int, oversamples: Int, iterations: Int, auto_iterations: Bool, seed: Int,
    finite_word: Int, x_dev: Int, normalizer: Int,
) raises -> Float64:
    var noise = Float64(0.0)
    var addresses: List[Int] = [Int(UnsafePointer(to=noise))]
    var ints: List[Int] = [x, components_out, mean_out, variance_out, ratio_out, singular_out, rows, cols, components,
                           oversamples, iterations, 1 if auto_iterations else 0, seed, finite_word, x_dev,
                           normalizer]
    _ = split_unit_seam(SPLIT_UNIT_LINALG, SEAM_LINALG_PCA_RANDOMIZED_DEVICE, addresses, ints^)
    var answer = noise
    return answer
