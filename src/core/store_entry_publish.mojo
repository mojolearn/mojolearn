# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RESIDENT STORE TABLE'S PUBLICATION (lane w73-providers, 2026-12-14): `store_table_publish`, its ABI schema
and its key check, moved unchanged out of core/store_entry_table.mojo so that the store entry's own module
(x_prep/store_transport_device.mojo, which publishes) no longer imports the table's reader: the reader now asks this
column's publication on a miss (core/store_entry_table.mojo `xp_store_ref`, through core/seam_store.mojo), and the
publisher importing the reader back would close an import cycle. A LEAF of the floor: core/entry_table.mojo only.
Publication is a small metadata operation with no independent numerical work to split.
"""
from core.entry_table import entry_table_publish
from core.native_descriptor_abi import NativeDescriptorCall

comptime STORE_TRANSPORT_ABI = "mojolearn.store.transport.v1"


def store_entry_key_check(mode: Int, vendor: Int) raises:
    # The words of core/prep_entry_table.mojo `_prep_entry_key_check`: the
    # callers' key was a PrepEntryKey before, and its refusal is unchanged.
    if mode < 0 or mode > 1 or vendor < 0 or vendor > 3:
        raise Error("native prep entries: invalid tier/vendor key")


def store_table_publish(mode: Int, vendor: Int, publisher: Int,
    schemas: List[String], operations: List[Int], entries: List[NativeDescriptorCall]) raises:
    """Publish the store entry of the GPU image (`mode`, `vendor`). Vendor
    word 0 (a host image) is refused: the host has no device store."""
    store_entry_key_check(mode, vendor)
    if vendor == 1 and mode == 1:
        comptime NAME = "MojolearnEntriesStoreIdenticalMetalV1"
        entry_table_publish[NAME](mode, vendor, publisher, schemas, operations, entries)
        return
    if vendor == 1 and mode == 0:
        comptime NAME = "MojolearnEntriesStoreFastMetalV1"
        entry_table_publish[NAME](mode, vendor, publisher, schemas, operations, entries)
        return
    if vendor == 2 and mode == 1:
        comptime NAME = "MojolearnEntriesStoreIdenticalCUDAV1"
        entry_table_publish[NAME](mode, vendor, publisher, schemas, operations, entries)
        return
    if vendor == 2 and mode == 0:
        comptime NAME = "MojolearnEntriesStoreFastCUDAV1"
        entry_table_publish[NAME](mode, vendor, publisher, schemas, operations, entries)
        return
    if vendor == 3 and mode == 1:
        comptime NAME = "MojolearnEntriesStoreIdenticalHIPV1"
        entry_table_publish[NAME](mode, vendor, publisher, schemas, operations, entries)
        return
    if vendor == 3 and mode == 0:
        comptime NAME = "MojolearnEntriesStoreFastHIPV1"
        entry_table_publish[NAME](mode, vendor, publisher, schemas, operations, entries)
        return
    raise Error("native prep entries: unsupported execution key")
