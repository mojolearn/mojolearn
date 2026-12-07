# SPDX-License-Identifier: Apache-2.0
"""THE MULTI-GPU DRIVERS' MERGES AND ADMISSION (lane P1b MULTI-GPU-REST, 2026-12-07): core/parallel_drive.mojo's pure
bodies against values that follow from their definitions, host column, no state and no device:

  par_rebase_offsets   two tree ranges, tables [0, 3, 7] (trees of 3 and 4 nodes) and [0, 5] (one tree of 5): the
                       joined table is [0, 3, 7, 12] (the second range's boundaries shifted by the first's 7 nodes);
                       the forest join of parallel_ensemble.fit_forest
  par_gather_cols /    columns 1 .. 2 of the 3 x 4 block 0 .. 11 are [1, 2, 5, 6, 9, 10]; placed back into a zero
  par_place_cols       block at column 1 they give the original columns there and zeros elsewhere; the column join of
                       parallel_preprocessing.fit_scaler
  par_shards           10 units over 3 devices with no width: blocks of ceil(10 / 3) = 4, [0, 4, 4, 8, 8, 10]; 5 units
                       in width 2: [0, 2, 2, 4, 4, 5]; the row blocks of every holder and of transform_scaler,
                       predict_gaussian_process_classifier
  par_devices          float64 words [0, 2] are devices (0, 2); a fraction, a negative and a repeat are refused in the
                       old doors' words; every function's `devices=`

Driver: checks/native_tests/parallel_drive_check.mojo. The fault arms (tools/identity_lanes/native_faults.checks) each
change one step of these bodies and must fail here.
"""
from core.parallel_drive import par_rebase_offsets, par_gather_cols, par_place_cols, par_shards, par_devices
from core.parallel_plan_run import PLAN_DEVICES_REFUSAL


def _same_ints(got: List[Int], want: List[Int], what: String) raises:
    if len(got) != len(want):
        raise Error(what + ": " + String(len(got)) + " values, want " + String(len(want)))
    for i in range(len(want)):  # small-loop(a check's few values)
        if got[i] != want[i]:
            raise Error(what + ": value " + String(i) + " is " + String(got[i]) + ", want " + String(want[i]))


def _rebase() raises:
    var parts = List[List[Int32]]()
    var first: List[Int32] = [0, 3, 7]
    var second: List[Int32] = [0, 5]
    parts.append(first^)
    parts.append(second^)
    var joined = par_rebase_offsets(parts)
    var got = List[Int]()
    for i in range(len(joined)):  # small-loop(the joined table)
        got.append(Int(joined[i]))
    var want: List[Int] = [0, 3, 7, 12]
    _same_ints(got, want, "par_rebase_offsets")


def _columns() raises:
    var block = List[Float32](length=12, fill=0.0)
    for i in range(12):  # small-loop(the 3 x 4 block)
        block[i] = Float32(i)
    var gathered = par_gather_cols(Int(block.unsafe_ptr()), 3, 4, 1, 2, 4)
    var g = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(gathered.unsafe_ptr()))
    var got = List[Int]()
    for i in range(6):  # small-loop(the gathered columns)
        got.append(Int(g[i]))
    var want: List[Int] = [1, 2, 5, 6, 9, 10]
    _same_ints(got, want, "par_gather_cols")
    var placed = List[Float32](length=12, fill=0.0)
    par_place_cols(Int(placed.unsafe_ptr()), 3, 4, 1, Int(gathered.unsafe_ptr()), 2, 4)
    var back = List[Int]()
    for i in range(12):  # small-loop(the placed block)
        back.append(Int(placed[i]))
    var want_back: List[Int] = [0, 1, 2, 0, 0, 5, 6, 0, 0, 9, 10, 0]
    _same_ints(back, want_back, "par_place_cols")
    _ = len(block)
    _ = len(gathered)


def _shards() raises:
    var even = par_shards(10, 0, 3)
    var want_even: List[Int] = [0, 4, 4, 8, 8, 10]
    _same_ints(even, want_even, "par_shards(10, none, 3)")
    var wide = par_shards(5, 2, 3)
    var want_wide: List[Int] = [0, 2, 2, 4, 4, 5]
    _same_ints(wide, want_wide, "par_shards(5, 2, 3)")


def _refused(words: List[Float64], what: String) raises:
    var refused = False
    try:
        _ = par_devices(Int(words.unsafe_ptr()), len(words))
    except error:
        refused = String(error) == PLAN_DEVICES_REFUSAL
    _ = len(words)
    if not refused:
        raise Error("par_devices: " + what + " is not refused in the old doors' words")


def _devices() raises:
    var words: List[Float64] = [0.0, 2.0]
    var devices = par_devices(Int(words.unsafe_ptr()), len(words))
    _ = len(words)
    var want: List[Int] = [0, 2]
    _same_ints(devices, want, "par_devices([0, 2])")
    var fraction: List[Float64] = [0.5]
    _refused(fraction, "a fraction")
    var negative: List[Float64] = [-1.0]
    _refused(negative, "a negative index")
    var repeat: List[Float64] = [1.0, 1.0]
    _refused(repeat, "a repeated index")


def run_checks() raises:
    _rebase()
    _columns()
    _shards()
    _devices()
