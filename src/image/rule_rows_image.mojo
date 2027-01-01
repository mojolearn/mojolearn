# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE IMAGES AND OF neuralops (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo
THE RULE INTERFACE): `rule_rows_image(operation, ask, made)`, the answers of the derivative rules of image, medimg, ndimage and
neuralops, as autograd/rule_family.mojo asks a family for them.

  image/rules_windows.mojo        the extremes and ranks of ndimage's windows, by their own formulas (21000)
  image/rules_ndimage.mojo        ndimage's filters, spline prefilters, geometric maps, spectra and labels (8975 .. 8980; the
                                  Gaussian filters 21781)
  image/rules_spacing.mojo        ndimage's distance transforms in the spacing (23502). The functions of a user's program are asked of the
                                  unit integrate, which evaluates the programs (optimize/rules_program_windows.mojo)
  image/rules_fields.mojo         images resized and warped, by their own formulas (21780)
  image/rules_patches.mojo        feature_extraction.image's patches, by their own formulas (21110)
  image/rules_pixels.mojo         feature_extraction.image.img_to_graph, its own formula (21795)
  image/rules_registration.mojo   medimg's registrations step by step, its surface distances in the spacing (22318, 22319)
  neuralops/rules_networks.mojo   the layers by the backwards beside them, the linear layers' backwards, mpnn, deeponet, a fitted
                                  network's or operator's answer (22001, 22003 .. 22005, 24000)

WHICH UNIT COMPILES IT: `image`, the one that holds the tables of image/function_rows_image.mojo; the single library calls it
from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_constants_of
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade, RULE_T_VALUES
from autograd.rule_family import RuleFamily, rule_rows_of
from image.rules_fields import FIELDS_FIRST, fields_find, fields_state, fields_words
from image.rules_ndimage import (
    FN_RULE_NDIMAGE_FIRST, FN_RULE_NDIMAGE_GAUSSIAN, FN_RULE_NDIMAGE_LAST, fn_ndimage_find, fn_ndimage_rule, fn_ndimage_words,
)
from image.rules_patches import PATCHES_FIRST, patches_find, patches_state, patches_words
from image.rules_pixels import PIXELS_RULE, pixels_outputs, pixels_state, pixels_words
from image.rules_registration import (
    REGISTRATION_RULE, SURFACE_RULE, registration_find, registration_state, registration_words,
)
from image.rules_spacing import SPACING_RULE, spacing_admits, spacing_find, spacing_state, spacing_words
from image.rules_windows import WINDOWS_FIRST, fn_windows_find, fn_windows_state, fn_windows_words
from neuralops.rules_networks import (
    NEURALOPS_DEEPONET, NEURALOPS_FORWARD, NEURALOPS_LAYER, NEURALOPS_MPNN, NEURALOPS_NETWORK, deeponet_state, network_rule, neuralops_find,
    neuralops_rule, neuralops_words,
)

#: THE ARGUMENTS AN ANSWER DOES NOT DEPEND ON (lane w1106i): of a backward's answers, "path#k" for its output k
comptime IMAGE_CONSTANTS: StaticString = """
neuralops.gcn_conv_backward,neuralops.sage_conv_backward,neuralops.spectral_conv1d_backward,neuralops.spectral_conv2d_backward,neuralops.spectral_conv3d_backward|x
neuralops.gcn_conv_backward#1,neuralops.spectral_conv1d_backward#1,neuralops.spectral_conv2d_backward#1,neuralops.spectral_conv3d_backward#1|weight
neuralops.sage_conv_backward#1,neuralops.sage_conv_backward#3|lin_l_weight,lin_r_weight
neuralops.gcn_conv_backward#2,neuralops.sage_conv_backward#2|x,weight,edge_weight,lin_l_weight,lin_r_weight
"""


def _of_ndimage(rule: Int) -> Bool:
    """A rule of image/rules_ndimage.mojo."""
    return (rule >= FN_RULE_NDIMAGE_FIRST and rule <= FN_RULE_NDIMAGE_LAST) or rule == FN_RULE_NDIMAGE_GAUSSIAN


struct ImageRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name.startswith("neuralops."):
            return neuralops_find(name)
        if name.startswith("ndimage."):
            var rule = fn_windows_find(name)
            if rule < 0:
                rule = spacing_find(name)  # lane w1248
            return rule if rule >= 0 else fn_ndimage_find(name)
        if name == "feature_extraction.image.img_to_graph":
            return PIXELS_RULE
        if name.startswith("medimg."):
            var steps = registration_find(name)
            if steps >= 0:
                return steps
        var rule = patches_find(name)
        return rule if rule >= 0 else fields_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        if rule == REGISTRATION_RULE or rule == SURFACE_RULE:
            return True
        return (rule == WINDOWS_FIRST or rule == PATCHES_FIRST or rule == FIELDS_FIRST or rule == NEURALOPS_LAYER or rule == NEURALOPS_DEEPONET
                or rule == NEURALOPS_MPNN or rule == NEURALOPS_FORWARD or rule == NEURALOPS_NETWORK or rule == PIXELS_RULE or _of_ndimage(rule)
                or rule == SPACING_RULE)

    @staticmethod
    def words(name: String) raises -> String:
        if registration_find(name) >= 0:
            return registration_words(name)
        # (each name has words in one of the six only)
        return (fn_windows_words(name) + fn_ndimage_words(name) + fields_words(name) + neuralops_words(name)
                + patches_words(name) + pixels_words(name) + spacing_words(name))

    @staticmethod
    def traits(rule: Int) -> Int:
        if rule == SURFACE_RULE:
            return RULE_T_VALUES  # (the spacing of the voxels, given as a tensor)
        # (deeponet's bias, a trained number, and a Gaussian filter's sigma may be tensors)
        # (and a distance transform's sampling)
        return RULE_T_VALUES if (rule == NEURALOPS_DEEPONET or rule == FN_RULE_NDIMAGE_GAUSSIAN or rule == SPACING_RULE) else 0

    @staticmethod
    def inlines(rule: Int) -> Bool:
        return _of_ndimage(rule)

    @staticmethod
    def constants(call: RuleCall) raises -> List[String]:
        return rule_constants_of(IMAGE_CONSTANTS, call)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if _of_ndimage(rule):
            return fn_ndimage_rule(rule, call, r)
        if rule == NEURALOPS_NETWORK:
            return network_rule(call, r, arguments)
        return neuralops_rule(rule, call, r)

    @staticmethod
    def stated(rule: Int) -> Bool:
        if rule == REGISTRATION_RULE or rule == SURFACE_RULE:
            return True
        return (rule == WINDOWS_FIRST or rule == PATCHES_FIRST or rule == FIELDS_FIRST or rule == NEURALOPS_DEEPONET
                or rule == PIXELS_RULE or rule == SPACING_RULE)

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule == PIXELS_RULE:
            pixels_outputs(call, outputs, dims)

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        if rule == NEURALOPS_DEEPONET:
            return not call.complex  # (it reads the call's settings itself)
        if rule == SPACING_RULE:
            return spacing_admits(call) and stated_reads_all(call, False)
        # (a setting given as a tensor: a window and the patches have no rule then; a resized or warped image's refusal names the
        # setting)
        return stated_reads_all(call, rule == WINDOWS_FIRST or rule == PATCHES_FIRST)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if rule == REGISTRATION_RULE or rule == SURFACE_RULE:
            return registration_state(call, s)
        if rule == NEURALOPS_DEEPONET:
            return deeponet_state(call, s)
        if rule == PATCHES_FIRST:
            return patches_state(call, s)
        if rule == PIXELS_RULE:
            return pixels_state(call, s)
        if rule == SPACING_RULE:
            return spacing_state(call, s)
        return fn_windows_state(call, s) if rule == WINDOWS_FIRST else fields_state(call, s)


def rule_rows_image(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the images' and neuralops' rules to one question of the rule door (module note)."""
    return rule_rows_of[ImageRules](operation, ask, made)
