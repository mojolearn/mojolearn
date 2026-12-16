# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed Ridge/OLS checkpoint schema and loaded-model state plan."""
from std.memory import bitcast
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_scalar_text import archive_data_word
from core.native_archive_fields import native_archive_string, native_archive_exact, native_archive_ancestry_matches


struct NativeLinearArchivePlan(Movable):
    var coefficients: Int
    var features: Int
    var fit_intercept: Bool
    var intercept: Float64
    var alpha: Float64
    var mode: String
    var saved_as: String
    var class_mismatch: Bool
    # Format 2 (lane w3f3-k): a Ridge fitted on several targets stores coef
    # targets x features and one intercept per target; `intercepts` holds
    # them (`intercept` is the first).
    var targets: Int
    var intercepts: List[Float64]

    def __init__(out self):
        self.coefficients = -1
        self.features = 0
        self.fit_intercept = False
        self.intercept = 0.0
        self.alpha = 1.0
        self.mode = ""
        self.saved_as = ""
        self.class_mismatch = False
        self.targets = 1
        self.intercepts = List[Float64]()


# The model file's field readers (native_archive_field_index, _field, _string, _dtype, _exact, _needs_float_text,
# _ancestry_matches) moved unchanged to core/native_archive_fields.mojo (lane untangle-front, 2026-12-09): the archive
# reader of core/ and four families read them, and shared code never imports family code.


def native_linear_archive_plan(members: List[NativeArchiveDecoded], ancestry: List[String],
                                ridge: Bool, numpy: Bool, print_mode: Int = 2147483647) raises -> NativeLinearArchivePlan:
    var result = NativeLinearArchivePlan()
    # Format 1 (saved before lane w3f3-k) is format 2's one-target layout under the old name: the same members,
    # coef features words and one intercept. It is read as format 2; a 2-D coef under the old name is refused below.
    var fmt = native_archive_string(members, "format", numpy, print_mode)
    if fmt != "mojolearn-linear-2" and fmt != "mojolearn-linear-1":
        raise Error("model archive format does not match mojolearn-linear-2")
    result.saved_as = native_archive_string(members, "estimator", numpy, print_mode)
    if not native_archive_ancestry_matches(result.saved_as, ancestry):
        result.class_mismatch = True
        return result^
    var meta = native_archive_exact(members, "meta", "<i8", numpy)
    if members[meta].layout.count != 2:
        raise Error("model meta must hold two fields")
    result.mode = native_archive_string(members, "numeric_mode", numpy, print_mode)
    if result.mode != "identical" and result.mode != "fast":
        raise Error("invalid saved numeric_mode")
    result.coefficients = native_archive_exact(members, "coef", "<f4", numpy)
    result.features = Int(bitcast[DType.int64](archive_data_word(members[meta].layout.payload, 0, 8)))
    result.fit_intercept = archive_data_word(members[meta].layout.payload, 8, 8) != 0
    # Format 2: coef is features (one target) or targets x features, and
    # the intercept one value per target.
    var shape = members[result.coefficients].layout.shape.copy()
    if len(shape) == 2 and ridge and fmt == "mojolearn-linear-2" and shape[0] > 1 and shape[1] == result.features:
        result.targets = shape[0]
    elif len(shape) != 1 or members[result.coefficients].layout.count != result.features:
        raise Error("model coef does not match n_features_in_")
    var bias = native_archive_exact(members, "intercept", "<f8", numpy)
    if members[bias].layout.count != result.targets:
        raise Error(String("model intercept must hold one value") if result.targets == 1
                    else String("model intercept must hold one value per target"))
    for t in range(result.targets):  # small-loop(the targets' intercepts)
        result.intercepts.append(bitcast[DType.float64](archive_data_word(members[bias].layout.payload, 8 * t, 8)))
    result.intercept = result.intercepts[0]
    if ridge:
        var alpha = native_archive_exact(members, "alpha", "<f8", numpy)
        if members[alpha].layout.count != 1:
            raise Error("model alpha must hold one value")
        result.alpha = bitcast[DType.float64](archive_data_word(members[alpha].layout.payload, 0, 8))
    return result^
