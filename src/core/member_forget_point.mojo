# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE A REFIT OF A CLASS FORGETS ITS PREVIOUS FIT (lane w755a, 2026-12-23; moved unchanged out of
core/member_schema_state.mojo): the class names behind `MemberSchemaRecord.forget_at`, asked once per construction by
core/member_host_door.mojo. The MEMBER_FORGET_* words themselves stay beside the record.

Why its own module: the record (core/member_schema_state.mojo) is compiled into every library that names a state (22),
and through this one function it compiled the forest's class list (core/forest_class_names.mojo) into all of them: a
class added there rebuilt 22 libraries. Only the libraries that hold the host door read this table. No state."""
from core.forest_class_names import forest_file_class
from core.member_schema_state import (
    MEMBER_FORGET_NEVER, MEMBER_FORGET_AT_START, MEMBER_FORGET_AFTER_PARAMS, MEMBER_FORGET_AFTER_X_SHAPE,
)


def member_forget_point(name: String) -> Int:
    """The MEMBER_FORGET_* point of Python class `name` (core/member_schema_state.mojo's constants). Once per
    construction."""
    if name == "MinMaxScaler":
        return MEMBER_FORGET_AT_START
    if name == "StandardScaler":
        return MEMBER_FORGET_AFTER_PARAMS
    if (forest_file_class(name) or name == "GradientBoostingClassifier" or name == "GradientBoostingRegressor"):
        return MEMBER_FORGET_AFTER_X_SHAPE
    return MEMBER_FORGET_NEVER
