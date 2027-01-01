# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The words of a load and of an attribute that is set: a state made to be loaded, a block replaced in a live state, the
fitted shape carried as a block."""

#: THE FITTED SHAPE as a block (lane SFIX-CORE, 2026-12-06): int64 1 x 3 [features, outputs, classes] of a state made by
#: name whose family has no fitted-shape reading of its own (core/member_host_surface.mojo `member_host_shape_from_fit`:
#: the shape its last fit saw, kept in its record). Served by the C library's export / import entries
#: (capi/mojolearn_core_capi.mojo `_shape_carried`), NEVER sent to a member: index 0 of such a state's walk by index, so
#: a SAVE carries the shape and a RESTORE gives it back (an imported state of those families had no shape:
#: n_features_in_, the labels' restore and every shape read were refused in words). No member uses this name.
comptime MEMBER_BLOCK_FITTED_SHAPE = 63

#: `call.flags` of MEMBER_OP_NEW (lane w714): the state is made by a model file's load, whose blocks replace what the
#: construction makes. A layer made with random_state=None then takes no draw from the process's default sequence
#: (core/default_stream.mojo), so a load moves no later draw and runs on any thread. Set by core/member_host_door.mojo
#: `_new_made` for family NN_LAYER only; 0 for every other construction.
comptime MEMBER_NEW_LOADED = 1
#: `call.flags` of MEMBER_OP_IMPORT (lane w4-core-owed, THE SETTABLE ATTRIBUTE): `call.block` is a block a schema
#: attribute marked settable reads (its param "settable"), `call.x` its words with the new values written at the
#: attributes' places (a None value: no words); the LIVE state takes them, checked in its own words, or refuses with
#: nothing changed. Sent by core/member_host_params.mojo `_set_live`, only to a kind whose schema marks the param
#: (a member that takes it: transformer/causal_member.mojo, mamba/nn_block_member.mojo), and (lane w14-core item 2) by
#: core/member_schema_run.mojo `schema_attribute_assign` for a fitted attribute the schema marks "assignable": `call.x`
#: the whole block at its fitted shape, into a FITTED state, which replaces that block and stays fitted (scikit-learn's
#: `est.components_ = a`; a member that tells an assignment by "fitted and not MEMBER_IMPORT_DONE" reads it the same).
comptime MEMBER_IMPORT_SET = 8
