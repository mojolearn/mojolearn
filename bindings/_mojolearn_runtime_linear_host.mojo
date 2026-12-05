# SPDX-License-Identifier: Apache-2.0
# Host owner of the quasi-Newton, logistic regression and linear expansion doors. Split out of
# bindings/_mojolearn_runtime_classical_host.mojo (2026-11-07 host split, docs/build/HOT_GROUPS.md section 6) so
# it compiles as its own merged group: the same compiled functions, registered under the same names.
# bindings/_mojolearn_tokenizer_host.mojo keeps a native refusal under each name, and import setup replaces it
# with this module's entry (bindings/mojolearn/host_surface.py HOST_IMPORT_ALIASES). The Python types these
# entries allocate stay registered by their existing owner, which import setup loads first.
from core.experiment_guards_linear import LINEAR_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_host_numeric_mode, entry_host_vendor, entry_host_column, entry_flag
from std.sys.compile import is_defined
from bindings.qn_native_door import qn_c
from bindings.logistic_native_door import logistic_c
from bindings.x_linear_native_door import x_linear_c

comptime RUNTIME_LINEAR_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


def build__mojolearn_runtime_linear_host() -> PythonObject:
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_runtime_linear_host")
        module.def_py_c_function(qn_c, "qn_native_call")
        module.def_py_c_function(logistic_c, "logistic_native_call")
        module.def_py_c_function(x_linear_c, "x_linear_native_call")
        module.def_function[entry_host_numeric_mode]("runtime_linear_host_numeric_mode")
        module.def_function[entry_host_vendor]("runtime_linear_host_vendor")
        module.def_function[entry_host_column]("runtime_linear_host_column")
        module.def_function[entry_flag[RUNTIME_LINEAR_SABOTAGE]]("runtime_linear_host_sabotage")
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_runtime_linear_host: ", error))
