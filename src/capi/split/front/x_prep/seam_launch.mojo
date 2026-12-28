# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""x_prep/seam_launch.mojo IN A SPLIT BUILD (lane w956, 2026-12-27; staged over it by tools/ops/capi_split.py, overlay
"x_prep/seam_launch.mojo", for the front and every unit): the same names. A stage's generic launch is one read of its op word's
kept address (core/split_device_launches.mojo) and one call of it, in place of the single form's nine compares and a call; the
table is looked up once a program. The first program that names a word of a range asks the stack unit that compiles the
range's kernels (capi/split/unit_launchbase.mojo .. unit_launchcensoredlast.mojo answer SEAM_DEVICE_LAUNCHES by storing the address
of every launch they hold), once per range per process. Imports no x_prep module and no kernel: the unit that runs the programs
(prep) compiles none of the stage kernels, and an edit of one does not rebuild it.

COST (Care), a stage launch: one load, one out-of-line call (core/native_descriptor_call.mojo
`native_descriptor_call_spans`: two stores and a clear of an empty list) and one indirect call; no allocation (the refusal's
storage is the program's, made once a run, empty unless a launch refuses). Nothing a thread of a kernel runs changes."""
from std.atomic import Atomic, Ordering
from max.gpu.host import DeviceContext
from core.device_launch_ranges import (
    DEVICE_LAUNCH_CUT_CENSORED, DEVICE_LAUNCH_CUT_FITS, DEVICE_LAUNCH_CUT_FUNCTIONS, DEVICE_LAUNCH_CUT_FUNCTIONS_END,
    DEVICE_LAUNCH_CUT_LAWS, DEVICE_LAUNCH_CUT_LAWS_LAST, DEVICE_LAUNCH_CUT_LAWS_MORE, DEVICE_LAUNCH_CUT_ROWS,
    DEVICE_LAUNCH_CUT_ROWS_MORE, DEVICE_LAUNCH_CUT_SUMS, DEVICE_LAUNCH_KS_TAIL, DEVICE_LAUNCH_LAW_LAST, DEVICE_LAUNCH_LAW_MAPS,
    DEVICE_LAUNCH_SCORE_TAILS, DEVICE_LAUNCH_WORDS, check_device_launch_ranges, device_launch_censored_law,
)
from core.native_call_output import NativeCallOutput
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call_spans
from core.seam_ids_series import SEAM_DEVICE_LAUNCHES
from core.split_device_launches import device_launch_table
from core.split_unit import split_unit_seam
from core.split_unit_names import (
    SPLIT_UNIT_LAUNCHBASE, SPLIT_UNIT_LAUNCHCENSORED, SPLIT_UNIT_LAUNCHCENSOREDLAST, SPLIT_UNIT_LAUNCHCENSOREDMAPS,
    SPLIT_UNIT_LAUNCHFITS, SPLIT_UNIT_LAUNCHFUNCTIONS, SPLIT_UNIT_LAUNCHLAWS, SPLIT_UNIT_LAUNCHLAWSLAST, SPLIT_UNIT_LAUNCHLAWSMORE,
    SPLIT_UNIT_LAUNCHROWS, SPLIT_UNIT_LAUNCHROWSMORE, SPLIT_UNIT_LAUNCHSUMS,
)

comptime _WORDS = MutPointer[Int64, MutUntrackedOrigin]


@always_inline
def seam_launches() raises -> _WORDS:
    return device_launch_table()


@always_inline
def seam_launch_scratch() -> NativeCallOutput:
    """The storage a launch's refusal comes back through, the program's for its run: an empty list, no allocation."""
    return NativeCallOutput()


@always_inline
def seam_launch_admit(table: _WORDS, op: Int) raises:
    """Raises for a word with no launch, before the program's first allocation or copy ("x_prep: unknown op <word>", the single
    form's words); asks for its range at the range's first use. The single form refuses a word outside every family here in the
    same words, and a word inside one that has no kernel (a censored row of a law on whole numbers, say; no builder stages one)
    only at its launch: this form refuses both here."""
    if op < 0 or op >= DEVICE_LAUNCH_WORDS or Atomic.load[ordering=Ordering.ACQUIRE](table.unsafe_offset(op)) == 0:
        _ask(table, op)


def _ask(table: _WORDS, op: Int) raises:
    """Once per range per process (and before the refusal of a word no unit holds)."""
    check_device_launch_ranges()
    if op >= 0 and op < DEVICE_LAUNCH_WORDS:
        var addresses: List[Int] = [Int(table)]
        var ints: List[Int] = [DEVICE_LAUNCH_WORDS]
        if op < DEVICE_LAUNCH_CUT_ROWS or op >= DEVICE_LAUNCH_SCORE_TAILS:
            _ = split_unit_seam(SPLIT_UNIT_LAUNCHBASE, SEAM_DEVICE_LAUNCHES, addresses, ints^)
        elif op < DEVICE_LAUNCH_CUT_ROWS_MORE:
            _ = split_unit_seam(SPLIT_UNIT_LAUNCHROWS, SEAM_DEVICE_LAUNCHES, addresses, ints^)
        elif op < DEVICE_LAUNCH_CUT_LAWS:
            _ = split_unit_seam(SPLIT_UNIT_LAUNCHROWSMORE, SEAM_DEVICE_LAUNCHES, addresses, ints^)
        elif op < DEVICE_LAUNCH_CUT_LAWS_MORE:
            _ = split_unit_seam(SPLIT_UNIT_LAUNCHLAWS, SEAM_DEVICE_LAUNCHES, addresses, ints^)
        elif op < DEVICE_LAUNCH_CUT_LAWS_LAST:
            _ = split_unit_seam(SPLIT_UNIT_LAUNCHLAWSMORE, SEAM_DEVICE_LAUNCHES, addresses, ints^)
        elif op < DEVICE_LAUNCH_CUT_FITS or op == DEVICE_LAUNCH_KS_TAIL:
            _ = split_unit_seam(SPLIT_UNIT_LAUNCHLAWSLAST, SEAM_DEVICE_LAUNCHES, addresses, ints^)
        elif op >= DEVICE_LAUNCH_CUT_CENSORED:
            var law = device_launch_censored_law(op)
            if law < DEVICE_LAUNCH_LAW_MAPS:
                _ = split_unit_seam(SPLIT_UNIT_LAUNCHCENSORED, SEAM_DEVICE_LAUNCHES, addresses, ints^)
            elif law < DEVICE_LAUNCH_LAW_LAST:
                _ = split_unit_seam(SPLIT_UNIT_LAUNCHCENSOREDMAPS, SEAM_DEVICE_LAUNCHES, addresses, ints^)
            else:
                _ = split_unit_seam(SPLIT_UNIT_LAUNCHCENSOREDLAST, SEAM_DEVICE_LAUNCHES, addresses, ints^)
        elif op >= DEVICE_LAUNCH_CUT_FUNCTIONS and op < DEVICE_LAUNCH_CUT_FUNCTIONS_END:
            # (the special functions' words stand inside the next range)
            _ = split_unit_seam(SPLIT_UNIT_LAUNCHFUNCTIONS, SEAM_DEVICE_LAUNCHES, addresses, ints^)
        elif op < DEVICE_LAUNCH_CUT_SUMS:
            _ = split_unit_seam(SPLIT_UNIT_LAUNCHFITS, SEAM_DEVICE_LAUNCHES, addresses, ints^)
        else:
            _ = split_unit_seam(SPLIT_UNIT_LAUNCHSUMS, SEAM_DEVICE_LAUNCHES, addresses, ints^)
        if Atomic.load[ordering=Ordering.ACQUIRE](table.unsafe_offset(op)) != 0:
            return
    raise Error(String("x_prep: unknown op ", op))


@always_inline
def seam_launch_run(table: _WORDS, mut scratch: NativeCallOutput, op: Int, hq: MutPointer[Int32, MutAnyOrigin],
                    ctx: DeviceContext, f: MutPointer[Float32, MutAnyOrigin], q: MutPointer[Int32, MutAnyOrigin],
                    total: Int) raises:
    """The generic launch of op, a word admitted above (x_prep/launch_base.mojo `base_device_launch`'s words: the stage's units,
    the address of the caller's context, the device addresses of the arena and of the stage's words, the host address of the
    stage's words). The context is read where the caller holds it, for the length of this call, and named after it
    (capi/split/front/neighbors/seam_knn.mojo's form); a refusal is raised here in the launch's words."""
    var code = Int(table[unsafe_offset=op])
    var launch = Pointer(to=code).unsafe_bitcast[NativeDescriptorCall]()[]
    _ = code
    _ = native_descriptor_call_spans(launch, total, Int(Pointer(to=ctx)), Int(f), Int(q), Int(hq), 0, 0, scratch)
    _ = ctx
