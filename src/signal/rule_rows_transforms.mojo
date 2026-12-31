# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE SPHERICAL TRANSFORMS AND THE SPATIAL FILTERS (lane w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo
THE RULE INTERFACE): `rule_rows_transforms(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the
methods | the form | the fitted attribute | the parameters | the link).

  x_fft/rules_spheres.mojo   RealSHT and its kin (form `sphere`)
  filtered                   CSP, SPoC, Xdawn .transform (lane w1106): Z = F x of each epoch x, or the mean over the times of Z^2, its
                             logarithm or that less the mean over the deviation (below); a band power of 0 under the logarithm is
                             refused by the guard
  signal/rules_signal2.mojo  `packet_rule`: a wavelet packet tree's nodes and its reconstruction in the data it was made of, a frame
                             of its own, for a rule here reads what the CALL names (the path, the order), which the common frame
                             does not hand on (lane w1246)

WHICH UNIT COMPILES IT: `signal`, which holds the member families SIGNAL, FFT and SIGNAL_SPATIAL; the single library calls it from
autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.member_rule_kit import member_setting_refuse
from autograd.rule_door import RuleAsk, RuleMade, RULE_FIT_X
from signal.rules_signal2 import packet_rule
from x_fft.rules_spheres import sphere_rule

comptime TRANSFORM_LINES: StaticString = """
RealSHT.__call__,InverseRealSHT.__call__,RealVectorSHT.__call__,InverseRealVectorSHT.__call__|sphere||grid,norm,csphase|
CSP.transform,SPoC.transform|stated||n_components,transform_into,log,#filters_|filtered
Xdawn.transform|stated||#filters_|filtered
CSP.inverse_transform,SPoC.inverse_transform|matrix|||identity
WaveletPacket.get_level,WaveletPacket.__getitem__,WaveletPacket.reconstruct|stated||wavelet,mode,axis,maxlevel|packet
"""


def _standardized(call: RuleCall) -> Bool:
    """CSP and SPoC with log=False: the band power less its mean over its deviation."""
    return (not call.name.startswith("Xdawn.") and call.text("transform_into", String("average_power")) == "average_power"
            and call.at("log") >= 0 and not call.truth("log", True))


def _filtered(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    var n = s.p.dim(x, 0)
    var c = s.p.dim(x, 1)
    var t = s.p.dim(x, 2)
    var rows = s.p.dim(s.others[0], 0)
    var xdawn = call.name.startswith("Xdawn.")
    var k = rows if xdawn else min(rows, call.whole("n_components", 4))
    if k < 1:
        return -1
    var filters = s.p.reshape(s.p.narrow(s.others[0], 0, 0, k), [1, k, c])
    var signals = s.p.matmul(filters, x)  # (n, k, t)
    if xdawn or call.text("transform_into", String("average_power")) != "average_power":
        return signals if call.out_shape.count() == n * k * t else -1
    if call.out_shape.count() != n * k:
        return -1
    var power = s.p.reshape(s.mean(s.p.mul(signals, signals), [2]), [n, k])
    if _standardized(call):
        return s.p.div(power, s.p.reshape(s.others[1], [1, k]))  # (less a constant)
    return s.log(power)


struct TransformRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 12 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return TRANSFORM_LINES

    @staticmethod
    def owns(form: String) -> Bool:
        return form == "sphere"

    @staticmethod
    def whole(call: RuleCall, mut r: RuleBuild, columns: List[String]) raises -> Bool:
        return sphere_rule(call, r)

    @staticmethod
    def words(name: String) raises -> String:
        if not name.startswith("WaveletPacket."):
            return String("")
        return String(". Its rule serves the gradient of get_level, of a node and of reconstruct with respect to the data the tree was "
                      "made of. A tree whose node was replaced has none: detach it")

    @staticmethod
    def through() -> String:
        return String("those of a wavelet packet tree, in the data it was made of: fit any other on detached tensors")

    @staticmethod
    def states_whole(word: String) -> Bool:
        return word == "packet"

    @staticmethod
    def stated_whole(call: RuleCall, mut r: RuleBuild, word: String, state: Int, given: Int) raises -> Bool:
        if state < 0:
            return False
        return packet_rule(call, r) if given == RULE_FIT_X else member_setting_refuse(call, r)

    @staticmethod
    def state_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
        var x = call.array("X")
        var rows = call.whole("#filters_", 0)
        if x < 0 or call.in_shapes[x].ndim != 3 or rows < 1:
            return False
        names.append(String("filters_"))
        dims.append([rows, call.in_shapes[x].d[1]])
        if _standardized(call):
            names.append(String("std_"))
            dims.append([min(rows, call.whole("n_components", 4))])
        return True

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        var x = s.arg(String("X"))
        return _filtered(call, s, x) if x >= 0 else -1


def rule_rows_transforms(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the spherical transforms' and the spatial filters' classes to one question of the rule door (module note)."""
    return member_rows_of[TransformRules](operation, ask, made)
