# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ELEMENTWISE SPECIAL FUNCTIONS AS FunctionTransformer's (audit w760, 2026-12-23): the one-argument functions of the
table `mojolearn.special.elementwise.v1` (core/special_elem_eval.mojo: gamma, erfinv, erfcx, cbrt, sindg, expi, j0, k1e ..),
applied to every value of a prep program's array by one stage.

ONE BODY. The element is that table's own: its row (`sx_row`: the kernel, the slot the argument takes and the constant words of
the others) and its formula (`sx_eval`), over the float32 value widened exactly and rounded once, as special.<name> answers a
float32 array: FunctionTransformer(func='gamma').transform(X) and special.gamma(X) are the same words.

ONE KIND OF THE STAGE TABLE, ONE WORD A FUNCTION (x_prep/stage_split.mojo A KIND OF MANY WORDS): op word SE_BASE + c is the
function of public code c, a compile-time choice of formula with its constants, resolved once per launch; no other stage pays
for it.

WHICH (`se_served`): the functions of one argument and one real result. Not fresnel, shichi and sici (two results a value)
and not wofz (a complex one): a transform has one real value for each of X's.

A leaf: no state, no allocation, no launch; no x_prep import but the cells' accessors.
"""
from std.memory import bitcast
from core.cast_in import f32_to_f64_bits, f64_to_f32_bits
from core.d64_words import D64, dcanon
from core.special_elem_eval import sx_eval, sx_is_complex, sx_results, sx_row, SX_K1
from x_prep.common import FP, IP, p

#: the op words of the kind: one a public code of the table (0 names none) up to k1, the last it had when the kind was made.
#: The one-argument names added since (ellipk, ellipe .. of lane w766) are special's alone: core/schema/prep.json's
#: `spellings_of` excepts them, so no stage kernel is built for them
comptime SE_N = SX_K1 + 1


def se_served(code: Int) -> Bool:
    """Public code `code` of the table has one argument and one real result (compile time, or once per construction)."""
    if code < 1 or code >= SE_N:
        return False
    var row = sx_row(code)
    return row.given == 1 and sx_results(row.kernel) == 1 and not sx_is_complex(row.kernel)


def se_func_unit[CODE: Int](t: Int, f: FP, q: IP):
    """q = [X, OUT]; t = value. OUT = the function of public code CODE at X's word."""
    comptime KERNEL = sx_row(CODE).kernel
    comptime FIRST = sx_row(CODE).first
    comptime WORD0 = sx_row(CODE).word0
    comptime WORD1 = sx_row(CODE).word1
    comptime WORD2 = sx_row(CODE).word2
    var x = f32_to_f64_bits(UInt64(bitcast[DType.uint32](f.unsafe_load(p(q, 0) + t))))
    var r: D64
    comptime if FIRST == 1:
        r = sx_eval[KERNEL](WORD0, x, WORD2)[0]
    else:
        r = sx_eval[KERNEL](x, WORD1, WORD2)[0]
    f.unsafe_store(p(q, 1) + t, bitcast[DType.float32](f64_to_f32_bits(dcanon(r))))
