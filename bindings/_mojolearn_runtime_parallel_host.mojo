# SPDX-License-Identifier: Apache-2.0
# Host owner of the multi-device drivers, the neighbor query doors and forecasting. Split out of
# bindings/_mojolearn_tokenizer_host.mojo (2026-11-07 host split, docs/build/HOT_GROUPS.md section 6) so it
# compiles as its own merged group: the same compiled functions, registered under the same names.
# bindings/_mojolearn_tokenizer_host.mojo keeps a native refusal under each name, and import setup replaces it
# with this module's entry (python/mojolearn/host_surface.py HOST_IMPORT_ALIASES). The Python types these
# entries allocate stay registered by their existing owner, which import setup loads first.
from core.experiment_guards_neural import NEURAL_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from std.sys.compile import is_defined
from bindings.native_transport_door import transport_initialize
from bindings.parallel_shard_native_door import parallel_shard_c, ParallelIvfOwner, ParallelNeighborOwner
from bindings.neighbor_query_native_door import neighbor_query_c, neighbor_query_attribute_c
from bindings.parallel_forecast_native_door import parallel_forecast_c, ForecastGenerationLifetime
from bindings.tsa_public_native_door import tsa_c
from bindings.tsa_hw_route_unpack import register_tsa_hw_resident_owner, register_tsa_hw_resident_owner_identity
from bindings.parallel_neural_native_door import parallel_neural_c, ParallelNeuralOwner
from bindings.parallel_mlp_native_door import parallel_mlp_c
# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (`small_mlp_call` and `small_mlp_finalize`, SmallMLPTrainer's and MLPInference's native owner,
# bindings/small_mlp_native_door.mojo).
from bindings.parallel_causal_native_door import parallel_causal_c, RemoteStateLifetime, ParallelCausalOwner
from std.python.bindings import lookup_py_type_object
from bindings.py_type_registry import py_type_absent, py_type_attach
from bindings.native_process_pool_type_door import register_process_pool_owner
# Lane family-host-split-1 (2026-11-28; docs/build/HOT_GROUPS.md section 9): the parallel drivers of
# `classical_native_call` (`family_par_public`, `family_par_run`), out of bindings/_mojolearn_runtime_family_host.mojo
# with the pooled forest predictor's owner type. A driver runs an owner of any family, so this shared host is its home.
from bindings.classical_parallel_door import classical_parallel_c
from bindings.parallel_public_native_door import ParallelForestOwner

comptime RUNTIME_PARALLEL_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


def runtime_parallel_host_numeric_mode_binding() raises -> PythonObject:
    comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL, (
        "runtime parallel host requires MOJOLEARN_NUMERIC_IDENTICAL=1"
    )
    return PythonObject(GLOBAL_NUMERIC_MODE)


def runtime_parallel_host_vendor_binding() raises -> PythonObject:
    return PythonObject("cpu")


def runtime_parallel_host_column_binding() raises -> PythonObject:
    comptime assert TARGET_COLUMN == COLUMN_CPU, (
        "runtime parallel host requires MOJOLEARN_COLUMN_CPU"
    )
    return PythonObject(column_name(TARGET_COLUMN))


def runtime_parallel_host_sabotage_binding() raises -> PythonObject:
    return PythonObject(RUNTIME_PARALLEL_SABOTAGE)


# Registered by this owner, the one that allocates it (moved here from
# bindings/_mojolearn_tokenizer_host.mojo with its entry). Lookup-guarded like
# the classical host's registrars (bindings/py_type_registry.mojo): a second
# initialization in one process attaches the existing type object.
def register_remotestatelifetime(mut module: PythonModuleBuilder) raises:
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[RemoteStateLifetime]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[RemoteStateLifetime]("_RemoteStateLifetime")
        return
    py_type_attach(module.module, "_RemoteStateLifetime", existing)


# The neural trainer's native owner (bindings/parallel_neural_native_door.mojo):
# this binding is the only one that compiles that door and allocates the type.
def register_parallelneuralowner(mut module: PythonModuleBuilder) raises:
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[ParallelNeuralOwner]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[ParallelNeuralOwner]("_ParallelNeuralOwner")
        return
    py_type_attach(module.module, "_ParallelNeuralOwner", existing)


# The distributed IVF index's and the neighbor holders' native owners
# (bindings/parallel_shard_native_door.mojo): this binding is the only one
# that compiles that door and allocates the types.
def register_parallelivfowner(mut module: PythonModuleBuilder) raises:
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[ParallelIvfOwner]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[ParallelIvfOwner]("_ParallelIvfOwner")
        return
    py_type_attach(module.module, "_ParallelIvfOwner", existing)


def register_parallelneighborowner(mut module: PythonModuleBuilder) raises:
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[ParallelNeighborOwner]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[ParallelNeighborOwner]("_ParallelNeighborOwner")
        return
    py_type_attach(module.module, "_ParallelNeighborOwner", existing)


# The lifetime of an estimator's forecast predict generation
# (bindings/parallel_forecast_native_door.mojo): freed with the estimator, it
# asks the forecast workers to drop the models they built for it.
def register_forecastgenerationlifetime(mut module: PythonModuleBuilder) raises:
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[ForecastGenerationLifetime]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[ForecastGenerationLifetime]("_ForecastGenerationLifetime")
        return
    py_type_attach(module.module, "_ForecastGenerationLifetime", existing)


# The causal model's native owner (bindings/parallel_causal_native_door.mojo).
def register_parallelcausalowner(mut module: PythonModuleBuilder) raises:
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[ParallelCausalOwner]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[ParallelCausalOwner]("_ParallelCausalOwner")
        return
    py_type_attach(module.module, "_ParallelCausalOwner", existing)


# The pooled forest predictor's native owner (bindings/parallel_public_native_door.mojo), allocated by
# `family_parallel_native_call`; moved here with that entry from bindings/_mojolearn_runtime_family_host.mojo
# (lane family-host-split-1). Lookup-guarded like the registrars above.
def register_ParallelForestOwner(mut module: PythonModuleBuilder) raises:
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[ParallelForestOwner]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[ParallelForestOwner]("_ParallelForestOwner")
        return
    py_type_attach(module.module, "_ParallelForestOwner", existing)


def build__mojolearn_runtime_parallel_host() -> PythonObject:
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_runtime_parallel_host")
        # The process pool's record type (bindings/native_process_pool_type_door.mojo).
        register_process_pool_owner(module)
        register_parallelneuralowner(module)
        register_parallelcausalowner(module)
        register_parallelivfowner(module)
        register_parallelneighborowner(module)
        register_forecastgenerationlifetime(module)
        register_ParallelForestOwner(module)
        # The transport boundary these entries reach, set up as the tokenizer host does
        # (the same values; the tokenizer host initializes it first in one process).
        transport_initialize()
        module.def_py_c_function(parallel_shard_c, "parallel_shard_call")
        module.def_py_c_function(neighbor_query_c, "neighbor_query_call")
        module.def_py_c_function(neighbor_query_attribute_c, "neighbor_query_attribute_call")
        module.def_py_c_function(parallel_forecast_c, "parallel_forecast_call")
        module.def_py_c_function(tsa_c, "tsa_native_call")
        module.def_py_c_function(parallel_neural_c, "parallel_neural_call")
        module.def_py_c_function(parallel_mlp_c, "parallel_mlp_call")
        module.def_py_c_function(parallel_causal_c, "parallel_causal_call")
        module.def_py_c_function(classical_parallel_c, "family_parallel_native_call")
        register_remotestatelifetime(module)
        # The lifetime owner of ExponentialSmoothing's resident device copy, allocated by tsa_native_call.
        register_tsa_hw_resident_owner(module)
        module.def_function[runtime_parallel_host_numeric_mode_binding]("runtime_parallel_host_numeric_mode")
        module.def_function[runtime_parallel_host_vendor_binding]("runtime_parallel_host_vendor")
        module.def_function[runtime_parallel_host_column_binding]("runtime_parallel_host_column")
        module.def_function[runtime_parallel_host_sabotage_binding]("runtime_parallel_host_sabotage")
        # Owner identities need the finalized type objects (Mojo 1.2 creates
        # them in finalize(); see bindings/native_owner_registry.mojo).
        var published = module.finalize()
        register_tsa_hw_resident_owner_identity(published)
        return published
    except error:
        abort(String("failed to create _mojolearn_runtime_parallel_host: ", error))
