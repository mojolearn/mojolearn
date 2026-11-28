# SPDX-License-Identifier: Apache-2.0
# Host owner of the COMPOSITION operations: the estimators that hold a member of any family, and the archive
# readers that restore any estimator (lane host-split-1, 2026-11-28; docs/build/HOT_GROUPS.md section 8).
#   composition_native_call       the composition operations of `classical_native_call`
#                                 (bindings/classical_composition_door.mojo): Voting*, Stacking*, MultiOutput*,
#                                 OneVsRest, CalibratedClassifierCV, Bagging*, AdaBoost* (and DART*,
#                                 RandomTreesEmbedding: the boost owner's one file), the bagging members, the
#                                 KernelExplainer and PermutationExplainer, the host archive readers
#   prep_composition_native_call  IterativeImputer and RFE (bindings/prep_composition_native_door.mojo)
# Split out of bindings/_mojolearn_runtime_trees_host.mojo and bindings/_mojolearn_runtime_prep_host.mojo so
# that those hosts compile their own family only: a member's door imports its family's own doors, so a binding
# that can nest a member of any family holds every family. This binding (release family `shared`) is the one
# that does, beside the model selection host. The same compiled functions; the member dispatch inside them is
# unchanged (static calls, no table). bindings/_mojolearn_tokenizer_host.mojo keeps a native refusal under each
# name, and import setup replaces it with this module's entry (python/mojolearn/host_surface.py
# HOST_IMPORT_ALIASES). No native exposed type is registered here: the Python types these entries allocate stay
# registered by their existing owner, which import setup loads first.
from core.experiment_guards_linear import LINEAR_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from std.sys.compile import is_defined
from bindings.classical_composition_door import classical_composition_c
from bindings.prep_composition_native_door import prep_composition_c

comptime RUNTIME_COMPOSITION_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


def runtime_composition_host_numeric_mode_binding() raises -> PythonObject:
    comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL, (
        "runtime composition host requires MOJOLEARN_NUMERIC_IDENTICAL=1"
    )
    return PythonObject(GLOBAL_NUMERIC_MODE)


def runtime_composition_host_vendor_binding() raises -> PythonObject:
    return PythonObject("cpu")


def runtime_composition_host_column_binding() raises -> PythonObject:
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "runtime composition host requires MOJOLEARN_COLUMN_CPU"
    )
    return PythonObject(column_name(TARGET_COLUMN))


def runtime_composition_host_sabotage_binding() raises -> PythonObject:
    return PythonObject(RUNTIME_COMPOSITION_SABOTAGE)


def build__mojolearn_runtime_composition_host() -> PythonObject:
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_runtime_composition_host")
        module.def_py_c_function(classical_composition_c, "composition_native_call")
        module.def_py_c_function(prep_composition_c, "prep_composition_native_call")
        module.def_function[runtime_composition_host_numeric_mode_binding]("runtime_composition_host_numeric_mode")
        module.def_function[runtime_composition_host_vendor_binding]("runtime_composition_host_vendor")
        module.def_function[runtime_composition_host_column_binding]("runtime_composition_host_column")
        module.def_function[runtime_composition_host_sabotage_binding]("runtime_composition_host_sabotage")
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_runtime_composition_host: ", error))
