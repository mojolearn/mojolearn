# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""model_sha256: THE ONE SHA-256 of a fitted model, for every class whose model file the core writes.

Audit deleted-api-audit P2 (2026-12-09). The old package gave `model_sha256()` on the classical models host_model()
returned (bindings/mojolearn/_host_linear.py:52, _host_cluster.py:54, _forest_host.py:195, _gbdt_host.py:167 at
e8b04101e1^: HostLinearRegression, HostRidge, HostKernelDensity, HostIsolationForest, the host clusterers and
scalers, HostForest, HostGBDT); the C library served it on HostForest and HostGBDT only, each over its own bytes
(forest: the five model arrays; GBDT: the model text and the category map). Here it is ONE definition for every
fitted state: the SHA-256 (core/sha256.mojo) of the model file's bytes, the very bytes mojolearn_model_save writes
(core/member_meta_archive.mojo `meta_model_file_bytes`, the same choice as `meta_model_save_into`), so the digest of a
saved file equals the state's model_sha256 and any change of a weight, a setting or the labels the file holds changes
it. Hash changes against the old per-family digests (other bytes); the new definition wins.

Reached as the reserved attribute "model_sha256" of a class whose schema declares none (capi/mojolearn_core_capi.mojo
`mojolearn_estimator_attribute` / `_attribute_form`, as "feature_names_in_"), so every adapter reads it by name
through the C library; Python's generic method `model_sha256()` (python_capi/mojolearn_capi/_runtime.py
`_Estimator.model_sha256`). A state whose class has no model file is refused in the save's own words.

Cost: once per ask, one build of the file (as one save) and one SHA-256 pass over it; nothing kept, nothing on a fit,
predict or any loop. Serial by nature (one stream hash of one file).
"""

from core.abi.abi_core import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_run import SchemaAttributeRead, schema_text_read
from core.member_meta_archive import meta_model_file_bytes
from core.sha256 import sha256_hex

#: the reserved attribute's name (Python's zero-argument method of the same name)
comptime MODEL_SHA256_ATTRIBUTE = "model_sha256"


def model_sha256_hex(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> String:
    """The SHA-256 hex digest (64 lowercase hex digits) of the fitted state's model file bytes. Once per ask."""
    var bytes = meta_model_file_bytes(plan, record, state)
    return sha256_hex(bytes)


def model_sha256_read(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> SchemaAttributeRead:
    """`model_sha256_hex` as the one TEXT attribute form (one NUL-ended UTF-8 value), for the C attribute entries."""
    var hex = model_sha256_hex(plan, record, state)
    var bytes = hex.as_bytes()
    var shown = List[UInt8](capacity=len(bytes) + 1)
    for b in range(len(bytes)):  # small-loop(the 64 hex digits, once per ask)
        shown.append(bytes[b])
    shown.append(UInt8(0))
    _ = hex.byte_length()  # the digits are read through `bytes` above
    return schema_text_read(shown^)
