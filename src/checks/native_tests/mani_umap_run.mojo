# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""UMAP door RUN (`x_ann/mani_umap_run.mojo`) without Python.

Each fixture is one typed check or route decision: accepted and refused
values, the refusal wording, the legacy-ABI choice and the transform's reuse
of the fitted embedding. Independent fixtures run across the host's cores.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from core.cast_in import CAST_KIND_SIGNED, CAST_KIND_UNSIGNED, CAST_KIND_BOOL, CAST_KIND_FLOAT, CAST_KIND_BFLOAT
from x_ann.mani_umap_run import (
    UMAP_MODE_FAST, UMAP_MODE_IDENTICAL, umap_finite, umap_mode_code, umap_check_input, umap_check_neighbors,
    umap_check_spectral_samples, umap_check_pca_components, umap_check_singular_values, umap_check_spread,
    umap_init_shape_matches, umap_init_shape_refusal, umap_check_init_finite, umap_check_target_weight,
    umap_target_neighbors, umap_label_dtype_codable, umap_continuous_target_dims, umap_legacy_abi,
    umap_check_embedding, umap_check_transform_state, umap_check_transform_input, umap_transform_reuses_fit,
    umap_check_transform_output,
)
from core.spectral_init_notice import umap_neighbors_kept, umap_neighbors_truncated_words

comptime MANI_UMAP_RUN_FIXTURES = 18


def infinite() -> Float32:
    # a runtime overflow, not a literal: +inf
    var big = Float32.MAX
    return big * 2


def fixture(unit: Int) raises:
    if unit == 0:
        var x: List[Float32] = [0.0, 1.0, 2.0, 3.0]
        umap_check_input(Int(x.unsafe_ptr()), 4)
        umap_check_init_finite(Int(x.unsafe_ptr()), 4)
        require(umap_finite(Int(x.unsafe_ptr()), 4) and umap_finite(0, 0), "finite words and an empty span")
        _ = x
        umap_check_neighbors(10, 10)
        umap_check_spectral_samples(False, 10, 3)
        umap_check_spectral_samples(True, 1, 3)
        umap_check_pca_components(2, 2, 4)
        umap_check_spread(1.0)
        umap_check_target_weight(0.0)
        umap_check_target_weight(1.0)
        require(umap_mode_code("fast") == UMAP_MODE_FAST and umap_mode_code("identical") == UMAP_MODE_IDENTICAL
                and umap_mode_code("Fast") == -1, "mode codes")
    elif unit == 1:
        # Andrew 2026-12-06 (do what umap-learn does): n_neighbors at or above the rows is truncated, not refused
        # (the refusal "UMAP n_neighbors exceeds n_samples" is gone); one row is fitted as umap-learn fits it (a zero
        # embedding, core/manifold_member.mojo `_fit_one_row`), no row is refused.
        umap_check_neighbors(11, 10)
        umap_check_neighbors(15, 2)
        umap_check_neighbors(15, 1)
        try:
            umap_check_neighbors(15, 0)
            raise Error("accepted")
        except e:
            require(String(e) == "UMAP requires at least one sample", "no-row refusal wording")
        # one row: nothing truncated (umap-learn returns before it truncates or warns)
        require(umap_neighbors_kept(15, 1) == 15 and umap_neighbors_kept(2, 1) == 2, "one row: n_neighbors kept")
        # umap-learn: `X.shape[0] <= n_neighbors` keeps X.shape[0] - 1; the kernels' floor of 2 for two rows
        require(umap_neighbors_kept(15, 10) == 9 and umap_neighbors_kept(10, 10) == 9, "truncated to n - 1")
        require(umap_neighbors_kept(9, 10) == 9 and umap_neighbors_kept(5, 10) == 5, "below n: unchanged")
        require(umap_neighbors_kept(15, 3) == 2 and umap_neighbors_kept(15, 2) == 2 and umap_neighbors_kept(2, 2) == 2,
                "at least the kernels' 2")
        require(umap_neighbors_truncated_words(15, 10)
                == "n_neighbors is larger than the dataset size; truncating to 9 (n_neighbors=15, 10 samples)",
                "truncation warning words")
    elif unit == 2:
        try:
            umap_check_spectral_samples(False, 9, 3)
            raise Error("accepted")
        except e:
            require(String(e) == "UMAP has too few samples for spectral initialization", "spectral refusal wording")
    elif unit == 3:
        try:
            umap_check_pca_components(3, 2, 5)
            raise Error("accepted")
        except e:
            require(String(e) == "UMAP init='pca' needs n_components <= min(n_samples, n_features)",
                    "pca components refusal wording")
    elif unit == 4:
        var s: List[Float32] = [2.0, 0.0]
        umap_check_singular_values(Int(s.unsafe_ptr()), 1)
        try:
            umap_check_singular_values(Int(s.unsafe_ptr()), 2)
            raise Error("accepted")
        except e:
            require(String(e) == "UMAP init='pca' found a zero singular value", "singular value refusal wording")
        _ = s
    elif unit == 5:
        try:
            umap_check_spread(0.0)
            raise Error("accepted")
        except e:
            require(String(e) == "UMAP init='pca' found a zero spread", "spread refusal wording")
    elif unit == 6:
        require(umap_init_shape_matches(4, 2, 4, 2), "matching init shape")
        require(not umap_init_shape_matches(2, 3, 4, 2), "mismatched init shape")
        require(String(umap_init_shape_refusal("(2, 3)", 4, 2)) == "UMAP init array has shape (2, 3); (4, 2) is needed",
                "init shape refusal wording")
    elif unit == 7:
        var x: List[Float32] = [0.0, infinite()]
        try:
            umap_check_init_finite(Int(x.unsafe_ptr()), 2)
            raise Error("accepted")
        except e:
            require(String(e) == "UMAP init array must be finite", "init finite refusal wording")
        try:
            umap_check_input(Int(x.unsafe_ptr()), 2)
            raise Error("accepted")
        except e:
            require(String(e) == "UMAP input coordinates must be finite", "input finite refusal wording")
        _ = x
    elif unit == 8:
        try:
            umap_check_target_weight(1.5)
            raise Error("accepted")
        except e:
            require(String(e) == "UMAP target_weight must be in [0, 1]", "target_weight refusal wording")
    elif unit == 9:
        require(umap_target_neighbors(-1) == 0 and umap_target_neighbors(2) == 2, "kept target_n_neighbors")
        for refused in range(2):
            try:
                _ = umap_target_neighbors(refused)
                raise Error("accepted")
            except e:
                require(String(e) == "UMAP target_n_neighbors must be -1 or >= 2", "target_n_neighbors refusal")
    elif unit == 10:
        require(umap_label_dtype_codable(CAST_KIND_FLOAT, 4) and umap_label_dtype_codable(CAST_KIND_FLOAT, 8),
                "float32/64 labels")
        require(not umap_label_dtype_codable(CAST_KIND_FLOAT, 2), "float16 labels keep the object path")
        require(umap_label_dtype_codable(CAST_KIND_SIGNED, 8) and umap_label_dtype_codable(CAST_KIND_BOOL, 1),
                "signed and bool labels")
        require(umap_label_dtype_codable(CAST_KIND_UNSIGNED, 4) and not umap_label_dtype_codable(CAST_KIND_UNSIGNED, 8),
                "uint64 labels keep the object path")
        require(not umap_label_dtype_codable(CAST_KIND_BFLOAT, 2), "bfloat16 labels keep the object path")
    elif unit == 11:
        var y: List[Float32] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        var a = Int(y.unsafe_ptr())
        require(umap_continuous_target_dims(1, 6, 0, 6, a, 6) == 1, "1-D target width")
        require(umap_continuous_target_dims(2, 3, 2, 3, a, 6) == 2, "2-D target width")
        for arm in range(2):
            try:
                if arm == 0:
                    _ = umap_continuous_target_dims(3, 3, 2, 3, a, 6)
                else:
                    _ = umap_continuous_target_dims(2, 3, 2, 4, a, 6)
                raise Error("accepted")
            except e:
                require(String(e) == "UMAP continuous y must be finite with one row per sample",
                        "continuous target refusal wording")
        _ = y
    elif unit == 12:
        require(umap_legacy_abi(False, False, True, 2) and umap_legacy_abi(False, False, True, 3), "legacy ABI")
        require(not umap_legacy_abi(True, False, True, 2), "a start takes the extended ABI")
        require(not umap_legacy_abi(False, True, True, 2), "a target takes the extended ABI")
        require(not umap_legacy_abi(False, False, False, 2), "non-default extras take the extended ABI")
        require(not umap_legacy_abi(False, False, True, 4), "4 components take the extended ABI")
    elif unit == 13:
        var e_ok: List[Float32] = [0.0, 1.0]
        umap_check_embedding(True, Int(e_ok.unsafe_ptr()), 2)
        var e_bad: List[Float32] = [0.0, infinite()]
        for arm in range(2):
            try:
                if arm == 0:
                    umap_check_embedding(False, Int(e_ok.unsafe_ptr()), 2)
                else:
                    umap_check_embedding(True, Int(e_bad.unsafe_ptr()), 2)
                raise Error("accepted")
            except e:
                require(String(e) == "RuntimeError: UMAP returned an invalid embedding", "embedding refusal wording")
        _ = e_ok
        _ = e_bad
    elif unit == 14:
        umap_check_transform_state(5, 2, 5, 2, 3, 3)
        try:
            umap_check_transform_state(4, 2, 5, 2, 3, 3)
            raise Error("accepted")
        except e:
            require(String(e) == "UMAP fitted embedding shape differs from fitted configuration",
                    "fitted embedding refusal wording")
        try:
            umap_check_transform_state(5, 2, 5, 2, 4, 3)
            raise Error("accepted")
        except e:
            require(String(e) == "UMAP transform feature count differs from fitted data", "feature count refusal wording")
    elif unit == 15:
        var x: List[Float32] = [infinite()]
        try:
            umap_check_transform_input(Int(x.unsafe_ptr()), 1)
            raise Error("accepted")
        except e:
            require(String(e) == "UMAP transform input coordinates must be finite", "transform input refusal wording")
        _ = x
    elif unit == 16:
        var a: List[Float32] = [1.0, 2.0, 3.0, 4.0]
        var b: List[Float32] = [1.0, 2.0, 3.0, 4.0]
        var c: List[Float32] = [1.0, 2.0, 3.0, 5.0]
        require(umap_transform_reuses_fit(Int(a.unsafe_ptr()), Int(b.unsafe_ptr()), 2, 2, 2), "same bytes reuse the fit")
        require(not umap_transform_reuses_fit(Int(a.unsafe_ptr()), Int(c.unsafe_ptr()), 2, 2, 2), "different bytes run")
        require(not umap_transform_reuses_fit(Int(a.unsafe_ptr()), Int(b.unsafe_ptr()), 1, 2, 2), "different rows run")
        require(umap_transform_reuses_fit(0, 0, 2, 2, 0), "zero features with the fitted row count reuse the fit")
        _ = a
        _ = b
        _ = c
    else:
        var o: List[Float32] = [0.0, 1.0]
        umap_check_transform_output(True, Int(o.unsafe_ptr()), 2)
        try:
            umap_check_transform_output(False, Int(o.unsafe_ptr()), 2)
            raise Error("accepted")
        except e:
            require(String(e) == "RuntimeError: UMAP transform returned an invalid embedding",
                    "transform output refusal wording")
        _ = o


def test_fixtures() raises:
    check_cases("mani_umap_run", MANI_UMAP_RUN_FIXTURES, fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
