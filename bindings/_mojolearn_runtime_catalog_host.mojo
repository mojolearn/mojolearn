# SPDX-License-Identifier: Apache-2.0
# Host owner of the model catalog and the language-model corpus doors. Split out of
# bindings/_mojolearn_tokenizer_host.mojo (2026-11-07 host split, docs/build/HOT_GROUPS.md section 6) so it
# compiles as its own merged group: the same compiled functions, registered under the same names.
# bindings/_mojolearn_tokenizer_host.mojo keeps a native refusal under each name, and import setup replaces it
# with this module's entry (bindings/mojolearn/host_surface.py HOST_IMPORT_ALIASES). The Python types these
# entries allocate stay registered by their existing owner, which import setup loads first.
from core.experiment_guards_neural import NEURAL_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_host_numeric_mode, entry_host_vendor, entry_host_column, entry_flag
from std.sys.compile import is_defined
from bindings.native_transport_door import transport_initialize
from bindings.model_catalog_native_door import catalog_public_c
from bindings.lm_corpus_public_native_door import lm_corpus_public_c

comptime RUNTIME_CATALOG_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


def build__mojolearn_runtime_catalog_host() -> PythonObject:
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_runtime_catalog_host")
        # The transport boundary these entries reach, set up as the tokenizer host does
        # (the same values; the tokenizer host initializes it first in one process).
        transport_initialize()
        module.def_py_c_function(catalog_public_c, "catalog_public_call")
        module.def_py_c_function(lm_corpus_public_c, "lm_corpus_public_call")
        module.def_function[entry_host_numeric_mode]("runtime_catalog_host_numeric_mode")
        module.def_function[entry_host_vendor]("runtime_catalog_host_vendor")
        module.def_function[entry_host_column]("runtime_catalog_host_column")
        module.def_function[entry_flag[RUNTIME_CATALOG_SABOTAGE]]("runtime_catalog_host_sabotage")
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_runtime_catalog_host: ", error))
