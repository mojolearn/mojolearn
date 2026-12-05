# SPDX-License-Identifier: Apache-2.0
# Host owner of the sequence and convolution expansion doors. Split out of
# bindings/_mojolearn_tokenizer_host.mojo (2026-11-07 host split, docs/build/HOT_GROUPS.md section 6) so it
# compiles as its own merged group: the same compiled functions, registered under the same names.
# bindings/_mojolearn_tokenizer_host.mojo keeps a native refusal under each name, and import setup replaces it
# with this module's entry (python/mojolearn/host_surface.py HOST_IMPORT_ALIASES). The Python types these
# entries allocate stay registered by their existing owner, which import setup loads first; the two
# exceptions are SAGEConv's saved-state owner and the graph layers' cached-graph owner, registered here (the only
# image whose door allocates them).
from core.experiment_guards_neural import NEURAL_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_host_numeric_mode, entry_host_vendor, entry_host_column, entry_flag
from std.sys.compile import is_defined
from bindings.xseq_native_pack import xseq_c
from bindings.xcnn_native_pack import xcnn_c
from bindings.xcnn_sage_saved_owner_pack import register_sage_saved_owner
from bindings.xcnn_graph_store_owner_pack import register_graph_store_owner
from bindings.xcnn_resident_owner_pack import register_xcnn_resident_owner, XcnnResidentOwner
from bindings.native_owner_registry_unpack import register_native_owner_type
from bindings.native_owner_registry_run import native_owner_no_pins
from providers.python.batch_source_pyapi_door import BatchSourceOwner, BS_DOOR_RECURRENT
from autograd.session_lifetime import SESSION_MODE

comptime RUNTIME_XSEQ_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


def build__mojolearn_runtime_xseq_host() -> PythonObject:
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_runtime_xseq_host")
        module.def_py_c_function(xseq_c, "xseq_native_call")
        module.def_py_c_function(xcnn_c, "xcnn_native_call")
        # SAGEConv's saved host-form forward state (bindings/xcnn_sage_saved_owner_pack.mojo): this image
        # publishes the only door that allocates it, so it registers the type (once per process).
        register_sage_saved_owner(module)
        # GCNConv / SAGEConv's cached graph buffers (bindings/xcnn_graph_store_owner_pack.mojo): the same door, so
        # the same image registers the owner its views pin (once per process).
        register_graph_store_owner(module)
        # the CNN layers' resident tables (bindings/xcnn_resident_owner_pack.mojo, lane XCS wave 7): the same door
        # allocates them, so the same image registers the owner type (once per process)
        register_xcnn_resident_owner(module)
        # the recurrent estimators' fit(source=) keeps its opened source on the handle (lane w3i11-source-keep;
        # bindings/xseq_neural_native_door.mojo _rnn_fit_source): this image's own owner type
        _ = module.add_type[BatchSourceOwner[False, SESSION_MODE, BS_DOOR_RECURRENT]]("_BatchSourceOwner")
        module.def_function[entry_host_numeric_mode]("runtime_xseq_host_numeric_mode")
        module.def_function[entry_host_vendor]("runtime_xseq_host_vendor")
        module.def_function[entry_host_column]("runtime_xseq_host_column")
        module.def_function[entry_flag[RUNTIME_XSEQ_SABOTAGE]]("runtime_xseq_host_sabotage")
        # the release walk admits a resident-table owner found in a field as a native owner with no pins; registered
        # only AFTER finalize() (bindings/native_owner_registry_unpack.mojo), as bindings/_mojolearn_tokenizer_host.mojo
        var published = module.finalize()
        register_native_owner_type[XcnnResidentOwner](published, native_owner_no_pins)
        return published
    except error:
        abort(String("failed to create _mojolearn_runtime_xseq_host: ", error))
