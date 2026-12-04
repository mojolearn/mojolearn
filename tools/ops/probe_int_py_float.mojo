# SPDX-License-Identifier: Apache-2.0
# Probe (lane tc-audit-L7, 2026-12-04; RUN OWED): what Mojo's `Int(py=...)` does with a Python float.
# Decides whether MiniBatchDictionaryLearning / MiniBatchSparsePCA's door (`Int(py=max_iter * per_pass)`,
# bindings/dict_learning_native_unpack.mojo `_minibatch_words`) and the native member
# (`Int(words[12] * Float64(per_pass))`, core/xdecomp_member.mojo `_fit_dl` / `_fit_spca`, the word being
# `float(max_iter)`) agree for a non-integral max_iter. If the probe prints "truncates 7", they agree for every
# max_iter below 2**53 / per_pass; if it prints "refuses", the door refuses a float max_iter and the member must too.
# Run: bash tools/compile_slot.sh mojo run tools/ops/probe_int_py_float.mojo
from std.python import Python, PythonObject


def main() raises:
    var product = PythonObject(2.5) * PythonObject(3)
    try:
        print("truncates", Int(py=product))
    except e:
        print("refuses", String(e))
