# SPDX-License-Identifier: Apache-2.0
"""Prepared query cache/pins and the HDBSCAN member query state each record owns.

This opaque record lives only in the existing weak model record table, never
in estimator fields or archives. Its Python values are boundary lifetime pins;
all operation/count/buffer/snapshot state is typed Mojo. It never retains its
model and therefore creates no owner-to-model reference cycle.
"""
from std.python import Python, PythonObject
from core.hdbscan_query_api import (
    HDBSCAN_QUERY_ABI, HDBSCAN_QUERY_COUNT, HDBSCAN_QUERY_HOST, HdbscanQueryDriver, HdbscanQueryDimensions,
)
from core.member_abi import MemberPlan, MemberCall, member_free
from providers.python.neural_descriptor_pyapi_door import (
    NeuralDescriptorProvider, neural_descriptor_entry, neural_descriptor_connect_factory_once,
)


@fieldwise_init
struct HdbscanQueryConnection(Movable):
    var provider: PythonObject
    var driver: HdbscanQueryDriver
    var host: Bool


def hdbscan_query_connection(binding: PythonObject) raises -> HdbscanQueryConnection:
    var factory = neural_descriptor_entry(binding, "hdbscan_query_native_api_v1")
    var provider = neural_descriptor_connect_factory_once(factory, String(HDBSCAN_QUERY_ABI), HDBSCAN_QUERY_COUNT)
    var driver = HdbscanQueryDriver(provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry)
    var host = driver.metadata(HDBSCAN_QUERY_HOST)
    if host != 0 and host != 1:
        raise Error("HDBSCAN query provider: invalid host snapshot capability")
    return HdbscanQueryConnection(provider, driver^, host != 0)


@fieldwise_init
struct HdbscanQueryRecord(Movable, Writable):
    var binding: PythonObject
    var provider: PythonObject
    #: The record's HDBSCAN member plan (hdbscan/hdbscan_member.mojo; lane L4d, wave 6): the query provider's
    #: route and the resolved member entry.
    var plan: MemberPlan
    var dimensions: HdbscanQueryDimensions
    var raw: PythonObject
    var core_distances: PythonObject
    var labels: PythonObject
    var parents: PythonObject
    var lambdas: PythonObject
    var deaths: PythonObject
    var clusters: PythonObject
    var children: PythonObject
    var indices: PythonObject
    var offsets: PythonObject
    #: The record's member query state. It owns the device image's fitted
    #: snapshot (lane vdf-misc4, taken by its first query; none on the host
    #: image) and is freed, the snapshot released, when the record dies: a
    #: refit drops the model's query records, so does a binding change or the
    #: model's end.
    var state: Int

    def __del__(deinit self):
        if self.state != 0:
            var call = MemberCall(self.plan.route, self.state)
            member_free(self.plan, call)
        _ = self.provider

    def write_to(self, mut writer: Some[Writer]):
        writer.write("HdbscanQueryRecord")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)


# TOMBSTONE-NOTE (lane L4d, wave 6): `hdbscan_query_prepare` / `hdbscan_query_run` (the door's snapshot and run
# calls) moved into the HDBSCAN member (hdbscan/hdbscan_member.mojo `_query`); whole-repo rg: no other caller.
# Recoverable at 742af83e5c.
