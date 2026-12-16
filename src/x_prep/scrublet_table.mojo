# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Scrublet operations table (lane sc-scrublet-1, 2026-11-28; DB_OP_FIT lane sc-scrublet-2): the doublet
detector's x_prep entries of the GPU binding `_mojolearn_x_prep` (x_prep/scrublet_device.mojo) and of its CPU column
`_mojolearn_x_prep_host` (x_prep/host/scrublet_host.mojo) as one `NativeDescriptorCall` per image. The doublet
detector's RUN (x_prep/scrublet_run.mojo, run by the Python door and by the Prep member's kind 19) calls them with
plain values.

THE TWO COLUMNS. The CPU column answers DB_OP_EMBED, DB_OP_PROJECT and DB_OP_SCORE over host words; the RUN calls
them between its calls of the PCA owned-fit table (core/decomp_entry_table_pca.mojo) and the neighbors table's
exact search (core/neighbors_entry_table.mojo) of the CPU column, and it refuses DB_OP_FIT. The device column
answers DB_OP_FIT only: the whole fit in one call, X and the settings uploaded once, every stage on the x_prep
context (the PCA and the k-NN through their tables' device-view ops PCA_OP_FIT_DEVICE_X and NB_OP_SEARCH_DEVICE,
over this call's device buffers), the results downloaded once; it refuses the three host-word ids.

The same core/entry_table.mojo publication and lookup as the PCA table, separate slot names per tier and vendor,
and the same key: the `(mode, vendor)` an image records as its module attribute `x_prep_scrublet_native_key` when
it publishes (vendor words 0 cpu, 1 metal, 2 cuda, 3 hip, `neighbors_vendor_word`). The PCA and neighbors tables
are read with the same key, so the three operations of a fit run on one device in one mode.

Request layouts (a: addresses, p: Int words, f: Float64 words); n observed cells, G genes, g selected genes,
m simulated doublets, N = n + m, c components, kq = k + 1 neighbours per cell:
  DB_OP_EMBED    a [x (dense n x G, or the CSR data), indptr (int32 n + 1; 0 for dense), indices (int32; 0 for
                    dense), genes (int32 g), z (float32 N x g, out), pairs (int32 2m, out)]
                 p [n, G, nnz, csr, g, m, seed, log_transform]                              -> 0
  DB_OP_PROJECT  a [z (N x g), mean (g), components (c x g), y (float32 N x c, out)]
                 p [N, g, c]                                                                  -> 0
  DB_OP_SCORE    a [ids (uint32 N x kq), scores (float32 N, out), errors (float32 N, out), z (float32 n, out),
                    threshold (float32 1: in when given, out when automatic), above (int32 2, out: observed and
                    simulated scores above the threshold), predicted (uint8 n, out: 1 for a called doublet)]
                 p [n, m, k, kq, automatic]  f [expected_doublet_rate, stdev_doublet_rate]
                 -> DB_THRESHOLD_OK, or DB_THRESHOLD_NO_MODES (the automatic threshold found no two modes; the
                    scores and errors are written, z, above and predicted are not)
  DB_OP_FIT      a [x, indptr, indices, genes (as DB_OP_EMBED), pairs (int32 2m, out), then DB_OP_SCORE's six
                    outputs: scores, errors, z, threshold, above, predicted]
                 p [n, G, nnz, csr, g, m, seed, log_transform, c, k, kq, automatic, key mode, key vendor]
                 f [expected_doublet_rate, stdev_doublet_rate]
                 -> DB_OP_SCORE's outcome word (on DB_THRESHOLD_NO_MODES the words of z, above and predicted are
                    unspecified; the door refuses the fit). The key words name the PCA and neighbors tables the
                    call reads (the RUN's key: the same device and mode).
Every call is synchronous; the caller keeps every addressed buffer alive until it returns and calls with the GIL
released. Publication and lookup are metadata operations with no independent numerical work to split.
A leaf of the prep family (no device import), so both x_prep bindings and the door read the one layout.
"""
from core.entry_table import entry_table_publish, entry_table_read
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from neighbors.neighbors_entry_table import NeighborsEntryKey, neighbors_ops_entry
from x_decomp.decomp_entry_table_pca import pca_ops_entry

comptime PREP_SCRUBLET_ABI = "mojolearn.preprocessing.scrublet.v1"
comptime DB_OP_EMBED = 0
comptime DB_OP_PROJECT = 1
comptime DB_OP_SCORE = 2
comptime DB_OP_FIT = 3
comptime DB_OPERATION_COUNT = 4


def db_pca_entry(key: NeighborsEntryKey) raises -> NativeDescriptorCall:
    """The PCA table of `key`, refused in the class's words when no image published it."""
    try:
        return pca_ops_entry(key)
    except error:
        raise Error("ImportError: mojolearn Scrublet: the decomposition binding's PCA table is not published for this "
                    "device (" + String(error) + "); import the class as mojolearn.Scrublet, which connects it")


def db_knn_entry(key: NeighborsEntryKey) raises -> NativeDescriptorCall:
    """The neighbors table of `key`, refused in the class's words when no image published it."""
    try:
        return neighbors_ops_entry(key)
    except error:
        raise Error("ImportError: mojolearn Scrublet: the base binding's neighbors table is not published for this "
                    "device (" + String(error) + "); import the class as mojolearn.Scrublet, which connects it")


def db_ops_check_spans(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int) raises:
    """Refuse a request whose spans do not match the layout before any word is read."""
    if not result:
        raise Error("scrublet ops: null result word")
    if (na > 0 and not aa) or (np > 0 and not pp) or (nf > 0 and not ff) or na < 0 or np < 0 or nf < 0:
        raise Error("scrublet ops: null or invalid request span")
    if operation == DB_OP_EMBED:
        if na != 6 or np != 8 or nf != 0:
            raise Error("scrublet ops: embed takes 6 addresses and 8 integers")
    elif operation == DB_OP_PROJECT:
        if na != 4 or np != 3 or nf != 0:
            raise Error("scrublet ops: project takes 4 addresses and 3 integers")
    elif operation == DB_OP_SCORE:
        if na != 7 or np != 5 or nf != 2:
            raise Error("scrublet ops: score takes 7 addresses, 5 integers and 2 floats")
    elif operation == DB_OP_FIT:
        if na != 11 or np != 14 or nf != 2:
            raise Error("scrublet ops: fit takes 11 addresses, 14 integers and 2 floats")
    else:
        raise Error("scrublet ops: unknown operation " + String(operation))


def db_ops_publish(key: NeighborsEntryKey, publisher: Int, entry: NativeDescriptorCall) raises:
    var schemas: List[String] = [String(PREP_SCRUBLET_ABI)]
    var operations: List[Int] = [DB_OPERATION_COUNT]
    var entries: List[NativeDescriptorCall] = [entry]
    if key.mode == 1 and key.vendor == 0:
        entry_table_publish["MojolearnEntriesPrepScrubletIdenticalCPUV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 0:
        entry_table_publish["MojolearnEntriesPrepScrubletFastCPUV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 1:
        entry_table_publish["MojolearnEntriesPrepScrubletIdenticalMetalV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 1:
        entry_table_publish["MojolearnEntriesPrepScrubletFastMetalV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 2:
        entry_table_publish["MojolearnEntriesPrepScrubletIdenticalCUDAV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 2:
        entry_table_publish["MojolearnEntriesPrepScrubletFastCUDAV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 3:
        entry_table_publish["MojolearnEntriesPrepScrubletIdenticalHIPV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 3:
        entry_table_publish["MojolearnEntriesPrepScrubletFastHIPV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    else:
        raise Error("native scrublet ops: unsupported execution key")
    _ = schemas
    _ = operations
    _ = entries


def db_ops_entry(key: NeighborsEntryKey) raises -> NativeDescriptorCall:
    var schema = String(PREP_SCRUBLET_ABI)
    if key.mode == 1 and key.vendor == 0:
        return entry_table_read["MojolearnEntriesPrepScrubletIdenticalCPUV1"](key.mode, key.vendor, 0, schema, DB_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 0:
        return entry_table_read["MojolearnEntriesPrepScrubletFastCPUV1"](key.mode, key.vendor, 0, schema, DB_OPERATION_COUNT)
    if key.mode == 1 and key.vendor == 1:
        return entry_table_read["MojolearnEntriesPrepScrubletIdenticalMetalV1"](key.mode, key.vendor, 0, schema, DB_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 1:
        return entry_table_read["MojolearnEntriesPrepScrubletFastMetalV1"](key.mode, key.vendor, 0, schema, DB_OPERATION_COUNT)
    if key.mode == 1 and key.vendor == 2:
        return entry_table_read["MojolearnEntriesPrepScrubletIdenticalCUDAV1"](key.mode, key.vendor, 0, schema, DB_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 2:
        return entry_table_read["MojolearnEntriesPrepScrubletFastCUDAV1"](key.mode, key.vendor, 0, schema, DB_OPERATION_COUNT)
    if key.mode == 1 and key.vendor == 3:
        return entry_table_read["MojolearnEntriesPrepScrubletIdenticalHIPV1"](key.mode, key.vendor, 0, schema, DB_OPERATION_COUNT)
    if key.mode == 0 and key.vendor == 3:
        return entry_table_read["MojolearnEntriesPrepScrubletFastHIPV1"](key.mode, key.vendor, 0, schema, DB_OPERATION_COUNT)
    raise Error("native scrublet ops: unsupported execution key")


def db_embed_call(entry: NativeDescriptorCall, x: Int, indptr: Int, indices: Int, genes: Int, z: Int, pairs: Int,
                  n: Int, genes_all: Int, nnz: Int, csr: Bool, g: Int, m: Int, seed: Int,
                  log_transform: Bool) raises:
    var addresses: List[Int] = [x, indptr, indices, genes, z, pairs]
    var ints: List[Int] = [n, genes_all, nnz, Int(csr), g, m, seed, Int(log_transform)]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, DB_OP_EMBED, addresses, ints, floats)


def db_project_call(entry: NativeDescriptorCall, z: Int, mean: Int, components: Int, y: Int, cells: Int, g: Int,
                    c: Int) raises:
    var addresses: List[Int] = [z, mean, components, y]
    var ints: List[Int] = [cells, g, c]
    var floats = List[Float64]()
    _ = native_descriptor_call(entry, DB_OP_PROJECT, addresses, ints, floats)


def db_score_call(entry: NativeDescriptorCall, ids: Int, scores: Int, errors: Int, z: Int, threshold: Int,
                  above: Int, predicted: Int, n: Int, m: Int, k: Int, kq: Int, automatic: Bool, rho: Float64,
                  se_rho: Float64) raises -> Int:
    var addresses: List[Int] = [ids, scores, errors, z, threshold, above, predicted]
    var ints: List[Int] = [n, m, k, kq, Int(automatic)]
    var floats: List[Float64] = [rho, se_rho]
    return native_descriptor_call(entry, DB_OP_SCORE, addresses, ints, floats)


def db_fit_call(entry: NativeDescriptorCall, key: NeighborsEntryKey, x: Int, indptr: Int, indices: Int, genes: Int,
                pairs: Int, scores: Int, errors: Int, z: Int, threshold: Int, above: Int, predicted: Int, n: Int,
                genes_all: Int, nnz: Int, csr: Bool, g: Int, m: Int, seed: Int, log_transform: Bool, c: Int, k: Int,
                kq: Int, automatic: Bool, rho: Float64, se_rho: Float64) raises -> Int:
    """DB_OP_FIT (the device column): every address a host address; returns the threshold's outcome word."""
    var addresses: List[Int] = [x, indptr, indices, genes, pairs, scores, errors, z, threshold, above, predicted]
    var ints: List[Int] = [n, genes_all, nnz, Int(csr), g, m, seed, Int(log_transform), c, k, kq, Int(automatic),
                           key.mode, key.vendor]
    var floats: List[Float64] = [rho, se_rho]
    return native_descriptor_call(entry, DB_OP_FIT, addresses, ints, floats)
