# SPDX-License-Identifier: Apache-2.0
"""The small helpers lane P3-F5 FN-SCI's typed function entries share (core/astro_fn_entry.mojo,
core/pde_fn_entry.mojo, core/portfolio_fn_entry.mojo, core/optimize_fn_entry.mojo, core/mcrisk_fn_entry.mojo,
core/pharmadev_fn_entry.mojo, core/pmx_fn_entry.mojo). Python-free; no state.

  f5_lent_text(address, length)  a TEXT param the generic call lends by address (core/function_call.mojo
                                 `FunctionTextSpec`: its UTF-8 bytes, alive for the call) as an owned String
  f5_shape_text(shape)           a shape as Python prints the tuple: "(0,)", "(0, 4)", "(2, 3, 3)" (refusals only)
  f5_companion(address)          the family table entry the route row lends by address (`FunctionRoute.companion`)
  f5_ints / f5_floats            the request's int and float spans as pointers

Cost: once per call each (a text of a few bytes, a shape of at most a few axes). Nothing per element."""
from core.native_descriptor_abi import NativeDescriptorCall

comptime F5IntPtr = MutPointer[Int, MutUntrackedOrigin]
comptime F5FloatPtr = MutPointer[Float64, MutUntrackedOrigin]


def f5_lent_text(address: Int, length: Int) raises -> String:
    """The lent UTF-8 bytes as an owned String ("" for none)."""
    if address == 0 or length <= 0:
        return String("")
    var bytes = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=address), length=length)
    return String(from_utf8=bytes)


def f5_shape_text(shape: List[Int]) -> String:
    """`repr(tuple(shape))`. Refusals only."""
    if len(shape) == 0:
        return String("()")
    if len(shape) == 1:
        return "(" + String(shape[0]) + ",)"
    var text = String("(")
    for k in range(len(shape)):  # small-loop(an array's axes, refusal only)
        text += (", " if k > 0 else "") + String(shape[k])
    return text + ")"


def f5_companion(address: Int) raises -> NativeDescriptorCall:
    """The column's family table the route row names by address (its plan keeps the entry alive)."""
    if address == 0:
        raise Error("RuntimeError: mojolearn core: a function entry was called without its family table (the route "
                    + "row names it)")
    return MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=address)[0]


@always_inline
def f5_ints(address: Int) -> F5IntPtr:
    return F5IntPtr(unsafe_from_address=address)


@always_inline
def f5_floats(address: Int) -> F5FloatPtr:
    return F5FloatPtr(unsafe_from_address=address)
