# SPDX-License-Identifier: Apache-2.0
"""Public GP prediction pins or private native score storage at UNPACK/PACK."""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from core.gp_native_score import GPRScoreValues, GPRScoreSnapshots
from core.metrics_reg_entry import metrics_reg_gp_r2
from bindings.arena_prog_native_door import _family_entries
from providers.python.neural_descriptor_pyapi_door import NeuralDescriptorProvider, neural_descriptor_connect_factory_once
from x_metrics.descriptor_schema import METRICS_PROGRAM_ABI, MP_OPERATION_COUNT
from bindings.family_common_pack import family_array
from bindings.classical_arrays_door import classical_address
from bindings.gp_keys_unpack import gp_keys
from bindings.py_balanced import py_item


struct GPRPredictionRoom(Movable):
    var rows: Int
    var mean: PythonObject
    var stddev: PythonObject
    var score: Optional[GPRScoreValues]

    def __init__(out self, rows: Int, private_mean: Bool, context: PythonObject) raises:
        self.rows = rows
        self.mean = PythonObject(None)
        self.stddev = PythonObject(None)
        self.score = None
        if private_mean:
            self.score = GPRScoreValues(rows)
        else:
            self.mean = family_array(Python.tuple(rows), "<f4", context)

    def mean_address(self) raises -> Int:
        if self.score:
            return self.score.value().prediction_address()
        return Int(py=classical_address(self.mean))


@fieldwise_init
struct GPCPredictionCodes(Movable):
    var codes: List[Int64]
    # Observable class objects stay pinned until prediction PACK or scoring
    # has applied their exact identity/type rules.
    var classes: PythonObject


def gpr_score_result(values: GPRScoreValues, target: PythonObject, cpu_metrics: PythonObject,
                     context: PythonObject) raises -> Float64:
    """R^2 of the stored prediction against `target`. `cpu_metrics` is None
    (the process's metrics image, as selected by the family context) or what
    a CPU route in a GPU installation holds: the R^2 program factory of the
    CPU metrics image."""
    var target_address = Int(py=classical_address(target))
    # Finite/copy refusal precedes the metrics-image selection, as in _Reg:
    # the snapshots are taken here (UNPACK); the typed entry builds and runs
    # the program over them (core/metrics_reg_entry.mojo METRICS_REG_GP_R2,
    # lane SC wave 6; was `gpr_score_prepare` here and its run below).
    var snapshots = GPRScoreSnapshots(values.prediction_address(), target_address, values.rows)
    var nk = gp_keys()
    var entries = PythonObject(None)
    var factory = cpu_metrics
    if cpu_metrics is None:
        var prog_context = py_item(context, nk[].k_family_metrics_prog_context)
        entries = _family_entries(PythonObject(None), "x_metrics", prog_context)
        factory = py_item(entries, nk[].k_metrics_program_native_api_v1)
    var provider = neural_descriptor_connect_factory_once(factory, String(METRICS_PROGRAM_ABI), MP_OPERATION_COUNT)
    var entry = provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry
    # TOMBSTONE: MOJOLEARN_ARENA_RANGES (unmeasured run-time arm; the ranges runner is the only route where the image has it) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 91975fa5b4.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_ARENA_RANGES.patch
    var result = Float64(0.0)
    var truth_at = Int(snapshots.truth.unsafe_ptr())
    var prediction_at = Int(snapshots.prediction.unsafe_ptr())
    var scalar_at = values.scalar_address()
    var rows = values.rows
    var py = Python()
    try:
        with GILReleased(py):
            result = metrics_reg_gp_r2(entry, truth_at, prediction_at, scalar_at, rows)
    finally:
        _ = provider
        _ = entries
        _ = factory
        _ = values
        _ = target
        _ = snapshots  # read by address inside the entry
    return result
