# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The host-column category programs of OrdinalEncoder and OneHotEncoder (moved out of prep_encoders.mojo by lane
oracle-G5b, 2026-12-04, so checks/native_tests/oracle_encode.mojo runs the same requests; a module with `main()`
cannot be imported). Importable; no `main()`, no `test_*`.

The programs are the typed builders the encode door builds through (bindings/prep_encode_cats_run.mojo,
bindings/prep_encode_ordinal_run.mojo, bindings/prep_encode_onehot_run.mojo) with the requests
bindings/prep_encode_native_door.mojo makes on the identical image (the sorted category fit with unique_cols,
CAT_FIT_UNIQUE), run on the host column by `prep_enc_host.enc_host_run`.
"""
from std.memory import bitcast
from x_prep.prep_encode_prog_run import EncProgram
from x_prep.prep_encode_cats_run import (
    CatAuto, CatBlock, CatFit, CAT_NONE, CAT_FIT_UNIQUE, cat_fit_stage, cat_auto_held, cat_auto_state,
    cat_codes_stage, cat_grouped_sizes,
)
from x_prep.prep_encode_ordinal_run import OrdinalApply, OrdinalInverse, ordinal_transform_stage, ordinal_inverse_stage
from x_prep.prep_encode_onehot_run import (
    OneHotApply, OneHotInverse, onehot_transform_stage, onehot_inverse_stage, onehot_widths, onehot_total,
)
from checks.native_tests.prep_enc_host import enc_host_run
from checks.native_tests.prep_cls_host import arena_words
from checks.native_tests.testsuite_cases import require


def int_word(arena: List[Float32], offset: Int) -> Int:
    return Int(bitcast[DType.int32](arena[offset]))


# ---------------------------------------------------------------- the fitted categories
def size_words(sizes: List[Int]) -> List[Float32]:
    # `_category_build`'s size words: the d sizes as float32 ([0.0] when empty).
    var words = List[Float32](length=max(len(sizes), 1), fill=0)
    for j in range(len(sizes)):  # small-loop(params: the per-column category counts)
        words[j] = Float32(sizes[j])
    return words^


def block_of(c: CatAuto, sizes: Bool) -> CatBlock:
    """The category record as owners 1 (block) and 2 (size words, when `sizes`) of the program (`_cat_block`)."""
    if sizes:
        return CatBlock(1, len(c.block), c.kmax, 2, max(len(c.sizes), 1))
    return CatBlock(1, len(c.block), c.kmax, CAT_NONE, 0)


def owners_of(x: List[Float32], c: CatAuto, sizes: Bool) -> List[List[Float32]]:
    var owners = List[List[Float32]]()
    owners.append(x.copy())
    owners.append(c.block.copy())
    if sizes:
        owners.append(size_words(c.sizes))
    return owners^


def fit_auto(x: List[Float32], n: Int, d: Int) raises -> CatAuto:
    """`_auto_fit` on the identical image: the sorted category fit with unique_cols, its typed state."""
    var prog = EncProgram(False)
    var plan = cat_fit_stage(prog, CatFit(n, d, 0, CAT_NONE, CAT_FIT_UNIQUE))
    var owners = List[List[Float32]]()
    owners.append(x.copy())
    var arena = enc_host_run(prog, owners)
    var address = Int(arena.unsafe_ptr())
    require(cat_auto_held(address, plan, d), "category fit: the unpacked plan did not hold its values")
    var state = cat_auto_state(address, plan, n, d)
    _ = arena^  # the state was read from these words
    return state^


def given_cats(values: List[Float32], sizes: List[Int32]) -> CatAuto:
    """The record of a given category list (`_given_categories`' float32 words, NaN last)."""
    var c = CatAuto()
    c.d = len(sizes)
    for j in range(c.d):  # small-loop(params: the per-column category counts)
        c.kmax = max(c.kmax, Int(sizes[j]))
    c.block = List[Float32](length=max(c.d * c.kmax, 1), fill=Float32(0))
    var at = 0
    for j in range(c.d):  # small-loop(params: four or five columns)
        var size = Int(sizes[j])
        for i in range(size):  # small-loop(params: one column's categories)
            c.block[j * c.kmax + i] = values[at + i]
        at += size
        c.sizes.append(size)
        var last = values[at - 1] if size > 0 else Float32(0)
        c.missing.append(size - 1 if size > 0 and last != last else -1)
    return c^


def no_groups(d: Int) -> List[List[Int]]:
    var groups = List[List[Int]]()
    for _ in range(d):  # small-loop(params: the columns)
        groups.append(List[Int]())
    return groups^


# ---------------------------------------------------------------- the programs
@fieldwise_init
struct Encoded(Movable):
    var words: List[Float32]    # the encoded (or inverted) block
    var unknown: List[Float32]  # the per-column unknown counts (transform) or [bad rows, first bad row] (inverse)


def ordinal_transform(c: CatAuto, x: List[Float32], n: Int, grouped: Bool, groups: List[List[Int]],
                      use_unknown: Bool, unknown_value: Float64, encoded_missing: Float64) raises -> Encoded:
    """`_ordinal_transform`'s request: the fitted `_missing` slots, the encoded missing value only with one."""
    var d = c.d
    var any_missing = False
    for j in range(d):  # small-loop(params: the per-column NaN slots)
        any_missing = any_missing or c.missing[j] >= 0
    var prog = EncProgram(False)
    var plan = ordinal_transform_stage(prog, OrdinalApply(n, d, 0, block_of(c, True), False, CAT_NONE, grouped,
        groups.copy(), use_unknown, unknown_value if use_unknown else 0.0, any_missing, c.missing.copy(),
        encoded_missing if any_missing else 0.0))
    var arena = enc_host_run(prog, owners_of(x, c, True))
    return Encoded(arena_words(arena, plan.encoded, n * d), arena_words(arena, plan.unknown, d))


def ordinal_inverse(c: CatAuto, z: List[Float32], n: Int, grouped: Bool, groups: List[List[Int]],
                    encoded_missing: Float64, encoded: Bool, unknown_value: Float64) raises -> Encoded:
    var d = c.d
    var sizes = cat_grouped_sizes(c.sizes, groups) if grouped else c.sizes.copy()
    var prog = EncProgram(False)
    var plan = ordinal_inverse_stage(prog, OrdinalInverse(n, d, 0, block_of(c, False), grouped, groups.copy(),
        sizes^, c.missing.copy(), encoded_missing, encoded, unknown_value if encoded else 0.0))
    var arena = enc_host_run(prog, owners_of(z, c, False))
    var bad = int_word(arena, plan.bad_count)
    var flags: List[Float32] = [Float32(bad), Float32(int_word(arena, plan.bad_rows) if bad > 0 else -1)]
    return Encoded(arena_words(arena, plan.values, n * d), flags^)


def onehot_sizes(c: CatAuto, grouped: Bool, groups: List[List[Int]]) -> List[Int]:
    return cat_grouped_sizes(c.sizes, groups) if grouped else c.sizes.copy()


def onehot_transform(c: CatAuto, x: List[Float32], n: Int, grouped: Bool, groups: List[List[Int]],
                     unknown_slots: Bool, drops: List[Int]) raises -> Encoded:
    var d = c.d
    var widths = onehot_widths(onehot_sizes(c, grouped, groups), drops)
    var total = onehot_total(widths)
    var prog = EncProgram(False)
    var plan = onehot_transform_stage(prog, OneHotApply(n, d, 0, block_of(c, True), False, CAT_NONE, grouped,
        groups.copy(), unknown_slots, widths^, drops.copy()), False)
    var arena = enc_host_run(prog, owners_of(x, c, True))
    return Encoded(arena_words(arena, plan.encoded, n * total), arena_words(arena, plan.unknown, d))


def onehot_inverse(c: CatAuto, z: List[Float32], n: Int, grouped: Bool, groups: List[List[Int]],
                   drops: List[Int], strict: List[Float64]) raises -> Encoded:
    var widths = onehot_widths(onehot_sizes(c, grouped, groups), drops)
    var prog = EncProgram(False)
    var plan = onehot_inverse_stage(prog, OneHotInverse(n, 0, block_of(c, False), widths^, drops.copy(), grouped,
        groups.copy(), strict.copy()))
    var arena = enc_host_run(prog, owners_of(z, c, False))
    var bad = int_word(arena, plan.bad_count)
    var flags: List[Float32] = [Float32(bad), Float32(int_word(arena, plan.bad_rows) if bad > 0 else -1)]
    return Encoded(arena_words(arena, plan.values, n * c.d), flags^)


def unknown_columns(x: List[Float32], n: Int, c: CatAuto) raises -> Int:
    """`_given_categories`' check_unknown (and handle_unknown='error''s): how many columns hold a value outside their
    categories."""
    var prog = EncProgram(False)
    var staged = cat_codes_stage(prog, n, c.d, 0, block_of(c, True), False)
    var arena = enc_host_run(prog, owners_of(x, c, True))
    var count = 0
    for j in range(c.d):  # small-loop(oracle: the per-column unknown counts)
        if arena[staged.unknown + j] > 0:
            count += 1
    return count


def no_strict(d: Int, hard: Bool) -> List[Float64]:
    return List[Float64](length=d, fill=1.0 if hard else 0.0)
