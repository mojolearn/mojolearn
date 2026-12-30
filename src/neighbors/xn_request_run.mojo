# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""One typed x_neighbors operation request on a native driver, and the
native scratch the neighbors RUN modules hand to operations.

`XnOpRequest` (neighbors/neighbors_graph_run.mojo) is the operation name and
its address, integer and float words; `xn_request_run` hands those words to
the image's native descriptor entry as spans. Nothing here imports Python:
the caller has released the GIL and keeps every addressed buffer alive.
"""
from core.device_route import DeviceRoute
from core.native_call_output import NativeCallOutput
from core.native_descriptor_call import native_descriptor_call_spans
from neighbors.handed_slot import HandedSlot
from neighbors.neighbors_native_driver import XnDriver
from neighbors.neighbors_graph_run import XnOpRequest
from x_neighbors.descriptor_schema import xn_operation_id


def xn_request_run(driver: XnDriver, request: XnOpRequest) raises -> Int:
    """Run `request` and return the operation's result word. An empty span
    has no address."""
    var aa = 0
    var pp = 0
    var ff = 0
    if len(request.a) > 0:
        aa = Int(request.a.unsafe_ptr())
    if len(request.p) > 0:
        pp = Int(request.p.unsafe_ptr())
    if len(request.f) > 0:
        ff = Int(request.f.unsafe_ptr())
    var output = NativeCallOutput()
    try:
        return native_descriptor_call_spans(driver.entry, xn_operation_id(request.name), aa, len(request.a),
                                            pp, len(request.p), ff, len(request.f), output)
    finally:
        # Integer addresses carry no lifetime information.
        _ = request
        _ = output


def xn_scratch_f32(count: Int) -> List[Float32]:
    """Zeroed float32 scratch of `count` words (one word for an empty span,
    so an operation is never handed a null address)."""
    return List[Float32](length=max(count, 1), fill=Float32(0.0))


def xn_scratch_i32(count: Int) -> List[Int32]:
    """Zeroed int32 scratch of `count` words (one word for an empty span)."""
    return List[Int32](length=max(count, 1), fill=Int32(0))


struct XnSteps(Movable):
    """What the operations of one run hand to each other (lane w1149): host scratch, or, on a GPU library with the hand-off
    store, slots of `route`'s device, which each operation reads and writes by their words where it read and wrote an
    address (x_neighbors/device_ops.mojo `_buf`, `_down`). Between two operations a step then neither comes down nor goes
    up. This value owns every step: the run names it again (`done`) after its last operation. A slot starts
    unwritten: each step is written whole by an operation before one reads it."""
    var there: Bool
    var route: DeviceRoute
    var floats: List[List[Float32]]
    var ints: List[List[Int32]]
    var slots: List[HandedSlot]

    def __init__(out self):
        """Host scratch."""
        self.there = False
        self.route = DeviceRoute(0)
        self.floats = List[List[Float32]]()
        self.ints = List[List[Int32]]()
        self.slots = List[HandedSlot]()

    def stay(mut self, route: DeviceRoute):
        """Slots of `route`'s device from here on."""
        self.there = True
        self.route = route

    def _slot(mut self, count: Int) raises -> Int:
        var made = HandedSlot()
        var word = made.make(self.route, max(count, 1), 1)
        self.slots.append(made^)
        return word

    def f32(mut self, count: Int) raises -> Int:
        """`count` float32 words (one for an empty span): their address, or their slot's word."""
        if self.there:
            return self._slot(count)
        self.floats.append(xn_scratch_f32(count))
        return xn_f32_at(self.floats[len(self.floats) - 1])

    def i32(mut self, count: Int) raises -> Int:
        """`f32` of int32 words."""
        if self.there:
            return self._slot(count)
        self.ints.append(xn_scratch_i32(count))
        return xn_i32_at(self.ints[len(self.ints) - 1])

    def done(self) -> Int:
        """The steps made. A run calls it after its last operation: the steps live until then."""
        return len(self.floats) + len(self.ints) + len(self.slots)


def xn_f32_at(values: List[Float32]) -> Int:
    """The address of `values`' first word, for a request: the caller names `values` again after the operation."""
    return Int(values.unsafe_ptr())


def xn_i32_at(values: List[Int32]) -> Int:
    """`xn_f32_at` of int32 words."""
    return Int(values.unsafe_ptr())
