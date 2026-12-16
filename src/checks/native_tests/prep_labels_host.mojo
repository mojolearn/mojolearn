# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The host-column label fit (moved out of prep_labels.mojo by lane oracle-G5b, 2026-12-04, so
checks/native_tests/oracle_encode.mojo runs the same fit; a module with `main()` cannot be imported). Importable; no
`main()`, no `test_*`. `label_fit` is the label door's `_label_fit_device` (bindings/prep_labels_native_door.mojo):
the presence route on the identical image, else the sort, over the typed label builders
(bindings/prep_labels_prog_run.mojo), run by `prep_enc_host.enc_host_run`.
"""
from std.math import isnan
from std.memory import bitcast
from x_prep.prep_encode_prog_run import EncProgram
from x_prep.prep_labels_prog_run import LabelWords, lab_fit_stage
from x_prep.label_fast import IDN_LABEL
from checks.native_tests.prep_enc_host import enc_host_run
from checks.native_tests.prep_cls_host import arena_words
from checks.native_tests.testsuite_cases import require


def word64(arena: List[Float32], at: Int) -> UInt64:
    return UInt64(bitcast[DType.uint32](arena[at])) | (UInt64(bitcast[DType.uint32](arena[at + 1])) << UInt64(32))


def label_fit(words: List[Float32], kind: Int, n: Int, nw: Int) raises -> List[Float32]:
    """`_label_fit_device`: the presence route, else the sort; the sorted distinct float32 class words."""
    var owners = List[List[Float32]]()
    owners.append(words.copy())
    comptime if IDN_LABEL:
        var prog = EncProgram(False)
        var plan = lab_fit_stage(prog, LabelWords(kind, n, nw, 0), True, False, False)
        var arena = enc_host_run(prog, owners)
        if bitcast[DType.int32](arena[plan.bad]) == 0:
            var K = Int(arena[plan.k])
            require(K > 0 and not isnan(arena[plan.u + K - 1]), "the presence fit found no class")
            return arena_words(arena, plan.u, K)
    var prog = EncProgram(False)
    var plan = lab_fit_stage(prog, LabelWords(kind, n, nw, 0), False, False, False)
    var arena = enc_host_run(prog, owners)
    var K = Int(arena[plan.k])
    require(K > 0 and not isnan(arena[plan.u + K - 1]), "a label has no exact float32 word")
    return arena_words(arena, plan.u, K)
