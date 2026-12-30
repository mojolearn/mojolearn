# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HOST DOOR'S BODIES THAT MAKE A STATE OR A RECORD, AS THEIR CALLERS IMPORT THEM (audit w1185a;
core/host_door_words.mojo, core/host_door_api.mojo), IN THE SINGLE LIBRARY: the names of core/member_host_door.mojo
handed on, each the same direct call it was. A split build stages capi/split/front/core/host_door_make_api.mojo over
this file: one call each through the front's entry, once per clone, per attribute read, per record or per admitted
class_weight dict, never per call of a fitted state."""
from core.member_host_door import (
    member_host_clone, member_host_attribute_state, member_host_record, member_host_cw_codes_spec,
)
