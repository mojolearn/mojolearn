# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The image door's typed rules without Python (typed-core L6b): nnU-Net's new-shape length and separate-z rule,
and skimage's mode translation (image/image_plan.mojo; bindings/x_image_door.mojo calls the same functions).
Independent fixtures run across the host's cores; the resampling itself is checked by image_resample.mojo and
oracle_image.mojo.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from image.resample_body import IMG_MODE_GRID_CONSTANT, IMG_MODE_MIRROR, IMG_FMODE_CONSTANT, IMG_FMODE_MIRROR
from image.image_plan import img_spacing_length, img_separate_z, img_lowres_axes, img_anisotropic, img_skimage_mode

comptime X_IMAGE_DOOR_RULES_FIXTURES = 3


def fixture(unit: Int) raises:
    if unit == 0:
        require(img_spacing_length(1.0, 2.0, 5) == 2, "round half to even (2.5 -> 2)")
        require(img_spacing_length(1.0, 2.0, 7) == 4, "round half to even (3.5 -> 4)")
        require(img_spacing_length(1.0, 100.0, 5) == 1, "at least one")
    elif unit == 1:
        var aniso: List[Float64] = [3.0, 1.0, 1.0]
        var iso: List[Float64] = [1.0, 1.0, 1.0]
        var lows = img_lowres_axes(aniso)
        require(len(lows) == 1 and lows[0] == 0, "lowres axis")
        require(img_anisotropic(aniso, 2.9) and not img_anisotropic(iso, 2.9), "anisotropy")
        require(img_separate_z(False, False, aniso, iso, 2.9, 3) == 0, "anisotropic current spacing")
        require(img_separate_z(False, False, iso, aniso, 2.9, 3) == 0, "anisotropic target spacing")
        require(img_separate_z(False, False, iso, iso, 2.9, 3) == -1, "isotropic")
        require(img_separate_z(True, False, aniso, iso, 2.9, 3) == -1, "forced off")
        require(img_separate_z(True, True, iso, iso, 2.9, 3) == -1, "forced on, three low axes")
        require(img_separate_z(False, False, aniso, iso, 2.9, 2) == -1, "a 2-D image has no z")
    else:
        var fmode = -1
        require(img_skimage_mode("constant", "resize", fmode) == IMG_MODE_GRID_CONSTANT and fmode == IMG_FMODE_CONSTANT,
                "constant")
        require(img_skimage_mode("reflect", "resize", fmode) == IMG_MODE_MIRROR and fmode == IMG_FMODE_MIRROR, "reflect")
        try:
            _ = img_skimage_mode("bogus", "resize", fmode)
            raise Error("accepted")
        except e:
            require(String(e).startswith("ValueError: resize: Unknown mode"), "mode refusal wording")


def test_fixtures() raises:
    check_cases("fixture", X_IMAGE_DOOR_RULES_FIXTURES, fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
