# SPDX-License-Identifier: Apache-2.0
# The tree family's resident readout (PACK only). Wave 5 lane L3c: the tree
# resident table (bindings/trees_resident_table_run.mojo) and its door-side
# pins lost their last writer when the forests and DART moved onto their
# members (lane typed-core-L3, wave 4: each member keeps its predict snapshot
# in its own slot), and were deleted; the operation `trees_resident_stats`
# answers from the members' counts (xtrees/trees_resident_counts.mojo).
from std.python import Python, PythonObject
from xtrees.trees_resident_counts import trees_resident_counts

# TOMBSTONE (wave 4h, lane typed-core-L3): `trees_resident_put_native` deleted: no caller (the members own this state).
# Code recoverable at the parent of the commit that removed it.
# TOMBSTONE (wave 5, lane L3c): the tree resident table (bindings/trees_resident_table_run.mojo) and its door-side
# pins here (`trees_resident_find/ids/keep/pin/unpin/forget/watch`, TreesResidentPins) deleted: no writer since the
# members own the snapshots. Code recoverable at 2d9db53ac1.


struct TreesResidentDeath(Movable, Writable):
    """The resident table's former model death record. Nothing constructs it
    since the table went (wave 5 lane L3c); the type stays registered because
    the classical host's alias spec names it (python/mojolearn/host_surface.py
    and _host_routes.py `types`, asserted by
    tools/test_runtime_partition_closures.py:344). Its end releases nothing."""
    var model_key: Int

    def __init__(out self, model_key: Int):
        self.model_key = model_key

    def write_to(self, mut writer: Some[Writer]):
        writer.write("_TreesResidentDeath(", self.model_key, ")")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)


def trees_resident_stats() raises -> PythonObject:
    """`(snapshots kept, bytes kept, uploads so far)` of the tree members'
    predict snapshots: a readout for the tools/ checks only."""
    var s = trees_resident_counts()
    return Python.tuple(PythonObject(s[0]), PythonObject(s[1]), PythonObject(s[2]))
