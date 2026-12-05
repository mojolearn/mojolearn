# SPDX-License-Identifier: Apache-2.0
# Host owner of the preprocessing and label doors (scalers, stateless and classifying transforms, encoders,
# string labels). Split out of bindings/_mojolearn_runtime_classical_host.mojo (2026-11-07 host split,
# docs/build/HOT_GROUPS.md section 6) so it compiles as its own merged group: the same compiled functions,
# registered under the same names. bindings/_mojolearn_tokenizer_host.mojo keeps a native refusal under each
# name, and import setup replaces it with this module's entry (bindings/mojolearn/host_surface.py
# HOST_IMPORT_ALIASES). The Python types these entries allocate stay registered by their existing owner, which
# import setup loads first.
# Lane host-split-1 (2026-11-28): IterativeImputer and RFE (they hold a member of any family) are the composition
# host's (prep_composition_native_call); label encoding (labels_native_call) and the generic attribute read
# (standard_scaler_attribute_call), which every classical family calls, are registered by the shared classical host.
from core.experiment_guards_linear import LINEAR_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_host_numeric_mode, entry_host_vendor, entry_host_column, entry_host_sabotage
from bindings.scaler_native_door import scaler_fit_c
from bindings.scaler_lifecycle_native_door import scaler_lifecycle_c
from bindings.minmax_native_door import minmax_lifecycle_c
from bindings.maxabs_native_door import maxabs_lifecycle_c
from bindings.prep_stateless_native_door import prep_stateless_c
from bindings.prep_classify_native_door import prep_classify_c
from bindings.prep_owner_native_door import prep_owner_c
from bindings.str_labels_native_door import str_labels_c
from bindings.robust_native_pack import robust_lifecycle_c

# The four host trivia functions (numeric mode, vendor, column, sabotage) are bindings/py_entry_common.mojo's
# (lane typed-core-pilot): the same bodies this file defined, registered below under the same four names (the
# registrations stay literal, so tools/mojo_registrations.py reads them as before).


def build__mojolearn_runtime_prep_host() -> PythonObject:
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_runtime_prep_host")
        module.def_py_c_function(scaler_fit_c, "standard_scaler_fit_native")
        module.def_py_c_function(scaler_lifecycle_c, "standard_scaler_native_call")
        module.def_py_c_function(minmax_lifecycle_c, "minmax_scaler_native_call")
        module.def_py_c_function(maxabs_lifecycle_c, "maxabs_scaler_native_call")
        module.def_py_c_function(prep_stateless_c, "prep_stateless_native_call")
        module.def_py_c_function(prep_classify_c, "prep_classify_native_call")
        module.def_py_c_function(prep_owner_c, "prep_encode_native_call")
        module.def_py_c_function(str_labels_c, "str_labels_native_call")
        module.def_py_c_function(robust_lifecycle_c, "robust_scaler_native_call")
        module.def_function[entry_host_numeric_mode]("runtime_prep_host_numeric_mode")
        module.def_function[entry_host_vendor]("runtime_prep_host_vendor")
        module.def_function[entry_host_column]("runtime_prep_host_column")
        module.def_function[entry_host_sabotage]("runtime_prep_host_sabotage")
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_runtime_prep_host: ", error))
