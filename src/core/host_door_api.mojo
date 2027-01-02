# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HOST DOOR AS ITS CALLERS IMPORT IT (audit w1185a, 2026-12-30; core/host_door_words.mojo), IN THE SINGLE LIBRARY:
the fit, the calls and the sizing of a state made by name, under the names core/member_host_door.mojo gives them. Here
the bodies are the library's own, so this file hands the names on and a call is the same direct call it was: nothing
added, nothing looked up.

A SPLIT BUILD stages capi/split/front/core/host_door_api.mojo over this file: the same names and signatures, each one
call through the entry the state's record keeps (`MemberSchemaRecord.door`), so a library that fits or calls a state
another state holds (a search's folds, a stack's members, a chain's links, a conformal class's model) compiles no
door. WHO IMPORTS THIS FILE: every caller of these names but the C root and core/member_present_entry.mojo, which are
the front's own and import the door. A new caller imports them from here.

The names that make a state (clone, an attribute that is a state, a record, a class_weight spec) are
core/host_door_make_api.mojo, whose types a library that only calls need not compile."""
from core.member_host_door import (
    member_host_fit, member_host_partial_fit, member_host_apply, member_host_call, member_host_call_result,
    member_host_admit_call, member_host_fit_result, member_host_fit_sparse_result, member_host_fit_checks,
    member_host_outputs_sized, member_host_feature_names, member_host_fit_of_set,
)
