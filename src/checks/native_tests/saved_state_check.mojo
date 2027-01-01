# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A saved state of another version of Mojolearn is refused in words by the survival, survx and biomed members
(survival/saved_state.mojo), and never completed by the arrays of the state it replaces.

  test_words        the counts alone: this version's pass; fewer or more numbers or arrays name another version and both
                    counts; a state without numbers or without arrays is incomplete
  test_aft          an AFT state of 8 numbers and 10 arrays (before ancillary covariates: 11 numbers now) through the
                    reader; the same state with 11 numbers is taken
  test_cox_tv       a CoxTimeVaryingFitter state of 17 numbers and 19 arrays (before formulas: 20 arrays now) through the
                    reader, into a new state and into a fitted one, whose own twentieth array must not complete it
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.device_route import DeviceRoute
from core.abi.abi_core import MemberCall, MemberMatrix, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_IMPORT_DONE
from core.member_dtypes import MEMBER_F64
from biomed.biomed_member import BiomedSlot, _import, _SlotPtr, _CallPtr, BIOMED_KIND_COX_TV
from survival.saved_state import saved_state_check
from survival.survival_member import SurvFitBlocks, surv_import
from survx.survx_member import SURVX_AFT_BLOCKS, SURVX_AFT_SCALARS


def _refusal(scalars: Int, blocks: Int) -> String:
    try:
        saved_state_check("WeibullAFTFitter", scalars, 11, blocks, 10)
    except error:
        return String(error)
    return String("")


def test_words() raises:
    require(_refusal(11, 10) == "", "this version's own state was refused: " + _refusal(11, 10))
    require(
        _refusal(8, 10) == "ValueError: WeibullAFTFitter: the saved state was written by another version of Mojolearn: it "
        + "holds 8 numbers and 10 arrays, and this version reads 11 and 10. Load it with the version that wrote it, or fit "
        + "and save again with this one", "an older state's refusal reads: " + _refusal(8, 10))
    require("another version" in _refusal(12, 10) and "another version" in _refusal(11, 9), "a state of other counts passed")
    require("incomplete" in _refusal(0, 10) and "incomplete" in _refusal(11, 0), "a state without its numbers passed")


def _aft(scalars: Int) raises -> String:
    """The refusal of an AFT state of `scalars` numbers and its ten arrays, one word each; "" when it is taken."""
    var fit = SurvFitBlocks()
    var fitted = False
    var numbers = List[Float64](length=scalars, fill=1.0)
    var words: List[Float64] = [1.0]
    var call = MemberCall(DeviceRoute(0), 0)
    call.block = MEMBER_BLOCK_SCALARS
    call.x = MemberMatrix(Int(numbers.unsafe_ptr()), 1, scalars, MEMBER_F64)
    surv_import(fit, fitted, call, SURVX_AFT_BLOCKS, SURVX_AFT_SCALARS, "WeibullAFTFitter")
    call.x = MemberMatrix(Int(words.unsafe_ptr()), 1, 1, MEMBER_F64)
    var said = String("")
    for b in range(SURVX_AFT_BLOCKS):  # small-loop(the state's arrays)
        call.block = MEMBER_BLOCK_FAMILY + b
        call.flags = MEMBER_IMPORT_DONE if b == SURVX_AFT_BLOCKS - 1 else 0
        try:
            surv_import(fit, fitted, call, SURVX_AFT_BLOCKS, SURVX_AFT_SCALARS, "WeibullAFTFitter")
        except error:
            said = String(error)
    _ = len(numbers)
    _ = len(words)
    require(fitted == (said == ""), "a refused state counts as fitted")
    return said^


def test_aft() raises:
    var old = _aft(8)
    require("written by another version of Mojolearn: it holds 8 numbers" in old, "an older AFT state: '" + old + "'")
    var own = _aft(SURVX_AFT_SCALARS)
    require(own == "", "this version's AFT state was refused: " + own)


def _cox_tv(mut slot: BiomedSlot, arrays: Int) raises -> String:
    """The refusal of a CoxTimeVaryingFitter state of 17 numbers and `arrays` arrays read into `slot`; "" when taken."""
    var numbers = List[Float64](length=17, fill=1.0)
    var call = MemberCall(DeviceRoute(0), 0)
    var state = _SlotPtr(unsafe_from_address=Int(MutPointer(to=slot)))
    var said = String("")
    for b in range(arrays + 1):  # small-loop(the state's blocks)
        call.block = MEMBER_BLOCK_SCALARS if b == 0 else MEMBER_BLOCK_FAMILY + b - 1
        call.x = MemberMatrix(Int(numbers.unsafe_ptr()), 1, 17 if b == 0 else 1, MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE if b == arrays else 0
        try:
            _import(state, _CallPtr(unsafe_from_address=Int(MutPointer(to=call))))
        except error:
            said = String(error)
    _ = len(numbers)
    _ = call.block
    require(slot.fitted == (said == ""), "a refused state counts as fitted")
    return said^


def test_cox_tv() raises:
    var slot = BiomedSlot()
    slot.kind = BIOMED_KIND_COX_TV
    var old = _cox_tv(slot, 19)
    require("CoxTimeVaryingFitter: the saved state was written by another version of Mojolearn" in old,
            "an older CoxTimeVaryingFitter state: '" + old + "'")
    var again = BiomedSlot()
    again.kind = BIOMED_KIND_COX_TV
    var own = _cox_tv(again, 20)
    require(own == "", "this version's CoxTimeVaryingFitter state was refused: " + own)
    var over = _cox_tv(again, 19)
    require("19 arrays" in over, "an older state was completed by the fitted one it replaced: '" + over + "'")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
