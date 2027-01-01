# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A PROGRAM MAPPED WITHOUT axis_size (lane w1341, 2026-12-31): the count of units is read from the arrays of each run, as
jax.vmap reads it from the arguments of a call when `axis_size` is not given ("If not provided, the mapped axis size is
inferred from arguments": JAX's public documentation).

A Program records its shapes, and a mapped program may hold the count of units in its words (autograd/program_vmap.mojo
`VmapResult.sized`), so there is no one mapped program before the count is known. Program.vmap(axis_size=None) therefore
answers a Program that HOLDS THE MAP: its slot (autograd/session_store.mojo SessionSlot) names the program before the map
and the map's axes (`vmap_steps`), and a run
  1. reads the count of units along each mapped input's axis: every mapped input must say the same count, refused in words
     that name the two inputs otherwise;
  2. takes the program made for that count, or makes it by the transform itself (`program_vmap`: the same words as
     `vmap(axis_size=n)` answers) and keeps it, the last VMAP_KEPT counts of a Program;
  3. runs it as any program is run: the same admission, plan and executor.
A map of such a Program is one more map in the list (jax.vmap of jax.vmap): its counts are read from the outermost axis in.
WHO TAKES ONE: run, run_dynamic, profile, Session.run, run_if, while_loop, vjp_if and vjp_while, whose arrays say the count,
also as the condition or the otherwise of such a call; and vmap. Every other reader of a Program refuses it in words
(autograd/session_parts.mojo `_sized_alone`): there is no array to read the count from.

CARE: one length test a Program call for every other program. A run of a program mapped so: a few words an input read, one
look among the kept counts; a new count: one transform (host words, no launch). State: the two lists of the Program's own
slot, freed with it. Unsafe memory operations: none here (`SessionArrays.extents` reads the caller's shape words as every
admission does)."""
from sequence.exec_trait import Exec
from autograd.ops_api import OpsSession
from autograd.program import OpsProgram
from autograd.program_vmap import VMAP_UNMAPPED, program_vmap
from autograd.rankn import rn_normalize_axis
from autograd.session_op_admit import SessionArrays
from autograd.session_parts import _program_of_handle, vmap_maps
from autograd.session_store import _SlotPtr

#: the programs a Program mapped without axis_size keeps, one a count of units; the oldest is freed for one more. By
#: judgment: an epoch of equal batches with a shorter last one meets two counts; a program is host words and its plan
comptime VMAP_KEPT = 8


def vmap_steps_with(slot: _SlotPtr, size: Int, in_axes: List[Int], out_axes: List[Int]) -> List[Int]:
    """The maps of the Program in `slot` and one more behind them (0 for `size`: read from a run's arrays)."""
    var steps = slot[].vmap_steps.copy()
    if len(steps) == 0:
        steps.append(0)
    steps[0] += 1
    steps.append(size)
    for k in range(len(in_axes)):  # small-loop(the program's inputs)
        steps.append(in_axes[k])
    for k in range(len(out_axes)):  # small-loop(the program's outputs)
        steps.append(out_axes[k])
    return steps^


def vmap_applied(p: OpsProgram, steps: List[Int], sizes: List[Int]) raises -> OpsProgram:
    """p mapped by every map of `steps` in its order, over `sizes` units each."""
    var n_in = p.n_in
    var n_out = len(p.outs)
    var made = p.copy()
    var at = 1
    for step in range(len(sizes)):  # small-loop(the maps: one, or a map of a map)
        var in_axes = List[Int](capacity=n_in)
        for k in range(n_in):  # small-loop(the program's inputs)
            in_axes.append(steps[at + 1 + k])
        var out_axes = List[Int](capacity=n_out)
        for k in range(n_out):  # small-loop(the program's outputs)
            out_axes.append(steps[at + 1 + n_in + k])
        var mapped = program_vmap(made, in_axes, out_axes, sizes[step])
        made = mapped.program.copy()
        at += 1 + n_in + n_out
    return made^


def vmap_first_sizes(steps: List[Int], n_in: Int, n_out: Int) -> List[Int]:
    """The counts the maps were given, 1 for a count read from a run's arrays: the program whose making says, when the map
    is asked, every refusal the transform has."""
    var sizes = List[Int]()
    for step in range(steps[0]):  # small-loop(the maps)
        sizes.append(max(steps[1 + step * (1 + n_in + n_out)], 1))
    return sizes^


def _said_by(input: Int) -> String:
    return String("axis_size") if input < 0 else "input " + String(input)


def _sizes_of(p: OpsProgram, steps: List[Int], arrays: SessionArrays, first: Int, count: Int) raises -> List[Int]:
    """THE COUNTS OF UNITS A RUN'S ARRAYS SAY, one a map: the size of each mapped input along its axis, the outermost map's
    axis read first and left out for the map inside it. Every mapped input of a map says the same count."""
    var n_in = p.n_in
    if count < n_in:
        raise Error("ValueError: this program takes " + String(n_in) + " input arrays, got " + String(count))
    var maps = steps[0]
    var width = 1 + n_in + len(p.outs)
    var sizes = List[Int](length=maps, fill=0)
    var said = List[Int](length=maps, fill=-1)  # by map: the input whose count stands in `sizes` (-1: axis_size)
    for step in range(maps):  # small-loop(the maps)
        sizes[step] = steps[1 + step * width]
    for k in range(n_in):  # small-loop(the program's inputs)
        var axes = 0
        for step in range(maps):  # small-loop(the maps)
            if steps[2 + step * width + k] != VMAP_UNMAPPED:
                axes += 1
        if axes == 0:
            continue
        var dims = arrays.extents(first + k, "program input " + String(k))
        if len(dims) != p.in_shapes[k].ndim + axes:
            raise Error("ValueError: vmap: input " + String(k) + " is mapped, so it has " + String(p.in_shapes[k].ndim + axes)
                        + " dimensions (the program's " + String(p.in_shapes[k].ndim) + " and the units'); got an array of "
                        + String(len(dims)))
        for behind in range(maps):  # small-loop(the maps, the outermost first)
            var step = maps - 1 - behind
            var word = steps[2 + step * width + k]
            if word == VMAP_UNMAPPED:
                continue
            var axis = rn_normalize_axis(word, len(dims))
            var units = dims.pop(axis)
            if sizes[step] == 0:
                if units < 1:
                    raise Error("ValueError: vmap: input " + String(k) + " holds no unit along its mapped axis")
                sizes[step] = units
                said[step] = k
            elif units != sizes[step]:
                raise Error("ValueError: vmap: the mapped inputs disagree on the count of units: " + _said_by(said[step])
                            + " says " + String(sizes[step]) + " and input " + String(k) + " has " + String(units)
                            + " along its mapped axis")
    return sizes^


def vmap_sized[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], slot: _SlotPtr, arrays: SessionArrays, first: Int, count: Int,
) raises -> Int:
    """The id of the program that runs for the Program in `slot` on the `count` arrays from `first` on: its own, or, for one
    mapped without axis_size, the program for the count of units the arrays say (module note). Once a run; `slot` belongs
    to the session `s`."""
    if len(slot[].vmap_steps) == 0:
        return slot[].pid
    # (lane w1410: the description read where it lies; every run copied it whole, a dozen lists, to read its input ranks)
    ref p = s[].programs[s[]._program_index(slot[].pid)]
    var sizes = _sizes_of(p, slot[].vmap_steps, arrays, first, count)
    var width = 1 + vmap_maps(slot)
    for at in range(0, len(slot[].vmap_made), width):  # small-loop(the kept counts: at most VMAP_KEPT)
        var same = True
        for step in range(len(sizes)):  # small-loop(the maps)
            same = same and slot[].vmap_made[at + 1 + step] == sizes[step]
        if same:
            return slot[].vmap_made[at]
    var mapped = vmap_applied(p, slot[].vmap_steps, sizes)  # (`p` is not read past here: the next line may move the programs)
    var pid = s[].add_program(mapped^)
    if len(slot[].vmap_made) >= VMAP_KEPT * width:
        s[].program_free(slot[].vmap_made[0])
        for _ in range(width):  # small-loop(one kept count's words)
            _ = slot[].vmap_made.pop(0)
    slot[].vmap_made.append(pid)
    for step in range(len(sizes)):  # small-loop(the maps)
        slot[].vmap_made.append(sizes[step])
    return pid


def vmap_component[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], handle: Int, owner: Int, what: String, arrays: SessionArrays,
) raises -> Int:
    """The id of a condition or an otherwise of the call whose first arrays are `arrays` (autograd/session_parts.mojo
    `_program_component`, which every call without arrays keeps): a program mapped without axis_size at the count of units
    those arrays say."""
    var slot = _program_of_handle(handle, what, True)
    if slot[].owner != owner:
        raise Error("ValueError: control and training components must belong to the same session")
    return vmap_sized[E](s, slot, arrays, 0, arrays.count)
