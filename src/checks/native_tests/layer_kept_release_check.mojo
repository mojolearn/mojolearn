# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A LAYER KEPT ENDS WITH THE GRAPH OF ITS FORWARD (lane w927a, 2026-12-25): autograd/function_node.mojo `FnNodes`
remembers by a layer's state the number of its last forward, whose words that forward's record owns. When a tape's next
graph releases the record, the number goes with it, so that a backward finds no forward and is refused by name in place of
reading freed words; a graph of another tape releases nothing; and an ended record never takes a later forward's number.

THE EXPECTED VALUES are the numbers written here. A verify test cannot state the first: a layer made again at a freed
layer's address is the allocator's choice. The states are numbers nobody dereferences (no record owns one). Serial: one
table of records per test."""
from std.testing import TestSuite
from autograd.function_node import FnNodes, FnRecord
from checks.native_tests.testsuite_cases import require
from sequence.exec import HostExec

comptime _LAYER = 77
comptime _TAPE = 1
comptime _OTHER_TAPE = 2


def _forward(mut nodes: FnNodes, serial: Int, generation: Int):
    """A forward of the layer in graph `generation` of the tape, the session's node number `serial`."""
    var record = FnRecord()
    record.serial = serial
    record.owner = _TAPE
    record.generation = generation
    record.member.state = _LAYER
    _ = nodes.add_record(record^)
    nodes.replaced[_LAYER] = serial
    nodes.graphs[_TAPE] = generation


def _kept(nodes: FnNodes) -> Int:
    """The number of the forward the layer is said to hold, -1 for none."""
    var last = nodes.replaced.find(_LAYER)
    return last.value() if last else -1


def test_the_number_ends_with_its_graph() raises:
    var ex = HostExec()
    var nodes = FnNodes()
    _forward(nodes, 5, 0)
    nodes.enter(ex, _OTHER_TAPE, 0)
    nodes.enter(ex, _OTHER_TAPE, 1)
    require(_kept(nodes) == 5, "another tape's graphs took the forward: " + String(_kept(nodes)) + ", want 5")
    nodes.enter(ex, _TAPE, 0)
    require(_kept(nodes) == 5, "a node of the same graph took the forward: " + String(_kept(nodes)) + ", want 5")
    nodes.enter(ex, _TAPE, 1)
    require(_kept(nodes) == -1, "the layer is still said to hold forward " + String(_kept(nodes)) + " of an ended graph")


def test_a_later_forward_stays() raises:
    var ex = HostExec()
    var nodes = FnNodes()
    _forward(nodes, 5, 0)
    nodes.replaced[_LAYER] = 9  # (the layer was called again, in a graph of another tape)
    nodes.enter(ex, _TAPE, 1)
    require(_kept(nodes) == 9, "the ended record took a later forward's number: " + String(_kept(nodes)) + ", want 9")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
