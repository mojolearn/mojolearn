# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MEMBER ROUTE OF THE SPLIT C LIBRARY (lane split-build, 2026-12-08): staged over core/member_route_resolve.mojo
by `tools/ops/capi_build.sh --split` (tools/ops/capi_split.py `stage`), and ONLY there; the single-unit build compiles
core/member_route_resolve.mojo itself. Same public names and the same answers; it imports no route row, no member and
no kernel: each family's row is in its family unit (core/split_unit.mojo), which runs the row's statements as the
single library's resolver does (capi/split/unit_<unit>.mojo).

Every module that imports the resolver (the C root, the host door, the META admissions, the core verify, the Mojo
API) gets this form in a split build, in the front and in every unit alike: no unit's compile reaches another
unit's rows through it.

ORDER OF THE ANSWER (core/member_route_resolve.mojo `member_route_refusal`): an unknown family, then the library's
device, vendor and mode rules (core/member_route_rule.mojo, here, no unit opened), then a family with no unit (the
"no route in this library" words), then the family's own rule, asked of its unit. `member_route` adds the
device-work address and the CrossVendor exception here, after the unit's plan, as the single library does after
its rows. ONCE PER STATE (construction) or route question; never per call.
"""
from core.member_abi import MemberPlan
from core.member_work_address import member_work_address  # lane fix-locks: the work address (was device_work_at here)
from core.member_families import MEMBER_FAMILIES_LIMIT, member_family_name
from core.column_metal_rule import column_metal_device_refusal  # a Metal library on a Mac that cannot run it
from core.member_route_rule import (
    member_route_device_refusal, member_route_mode_refusal, member_route_vendor_refusal, member_route_column_name,
)
from core.split_unit import split_unit_refusal, split_unit_route, split_unit_new_kind, split_unit_words
# GENERATED into the split stage by tools/ops/capi_split.py from tools/ops/capi_units.json: which unit holds a family,
# and the routed families' words (the single library's MEMBER_ROUTE_FAMILIES, in the units' order)
from core.split_unit_map_families import (
    split_unit_of_family, split_unit_kind_family, split_unit_words_family, SPLIT_ROUTED_FAMILIES,
)

#: The routed families, for the refusal's words (core/member_route_resolve.mojo's literal is what
#: tools/ops/gen_member_schema.py reads; tools/ops/capi_split.py checks every family there has a unit).
comptime MEMBER_ROUTE_FAMILIES = SPLIT_ROUTED_FAMILIES

#: The words of core/member_route_resolve.mojo (the kinds a question names).
comptime MEMBER_ROUTE_KIND_NONE = -1
comptime MEMBER_ROUTE_KIND_ANY = -2


def member_route_refusal(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) -> String:
    """The refusal text of a request this library cannot route, or "" when it can (core/member_route_resolve.mojo's
    words; a unit that cannot be loaded answers its loader's words)."""
    if family < 0 or family >= MEMBER_FAMILIES_LIMIT:
        return "ValueError: mojolearn core: unknown member family " + String(family)
    var refusal = column_metal_device_refusal(device, mode)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_vendor_refusal(vendor)
    if refusal.byte_length() > 0:
        return refusal^
    refusal = member_route_mode_refusal(mode)
    if refusal.byte_length() > 0:
        return refusal^
    var unit = split_unit_of_family(family)
    if unit < 0:
        return ("NotImplementedError: mojolearn core: the " + member_family_name(family) + " member family ("
            + String(family) + ") has no route in this library (" + member_route_column_name() + "); routed: "
            + MEMBER_ROUTE_FAMILIES)
    try:
        return split_unit_refusal(unit, family, kind, device, mode, vendor)
    except problem:
        return String(problem)


def member_route_unit(family: Int) -> Int:
    """The library unit that holds `family`'s row (core/split_unit_map_families.mojo), -1 for a family no unit holds (lane
    w1110e; core/member_route_resolve.mojo's form answers -1): what a session is told when it asks which unit holds a class,
    so that it asks that unit for the derivative rules of the class's methods (capi/mojolearn_core_capi.mojo
    `_function_reads_inside`, autograd/rule_door.mojo RULE_UNIT_OF). Once per estimator node per session; no unit is opened."""
    return split_unit_of_family(family)


def member_route_serves(family: Int) -> Bool:
    """Whether this library routes `family` (a unit holds its row). No unit is opened."""
    return split_unit_of_family(family) >= 0


def member_route_new_kind(family: Int, params: Int, count: Int) -> Int:
    """The kind a state made from raw NEW words names (core/member_route_resolve.mojo's rule, asked of the family's
    unit only for the kind-dependent families: `split_unit_kind_family`), else MEMBER_ROUTE_KIND_NONE. Once per
    construction."""
    if not split_unit_kind_family(family):
        return MEMBER_ROUTE_KIND_NONE
    try:
        return split_unit_new_kind(split_unit_of_family(family), family, params, count)
    except problem:
        # the construction's route names the unit's words when it is asked next (`member_route`)
        _ = problem
        return MEMBER_ROUTE_KIND_NONE


def member_route_words(family: Int, kind: Int, plan: MemberPlan, mut words: List[Float64]) raises:
    """THE ROUTE WORDS (spec C20), written by the family's unit (families with no route word: nothing; the unit
    answers nothing for them)."""
    if split_unit_words_family(family):
        split_unit_words(split_unit_of_family(family), family, kind, plan, words)


def member_route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    """The plan of a `family` member of `kind` on this library's column, from its unit's row (the same statements as
    the single library's), then the device-work address (core/member_route_resolve.mojo `member_route`). Raises the
    refusal's words otherwise. ONCE PER STATE.

    As the single library's `_member_route_rows`: a routed family goes straight to its row (the unit runs it, with
    the row's own checks and words); only a family no unit holds is answered by the refusal rule (its `_own_route`
    fallback: the library's rules, then "no route in this library")."""
    var unit = split_unit_of_family(family)
    if unit < 0:
        raise Error(member_route_refusal(family, MEMBER_ROUTE_KIND_ANY, device, mode, vendor))
    # (audit w704a) before the unit is opened: a Metal library that cannot run on this Mac (core/column_forward.mojo);
    # an empty text at compile time in every other library
    var metal = column_metal_device_refusal(device, mode)
    if metal.byte_length() > 0:
        raise Error(metal^)
    var plan = split_unit_route(unit, family, kind, device, mode, vendor)
    # lane fix-locks (2026-12-10), as core/member_route_resolve.mojo: core/member_work_address.mojo's one body (ROOT-0,
    # the Coordinator's 0, and the CPU column's context lock for a family that runs device sources on a CPU context)
    plan.member.work = member_work_address(family, plan.route.vendor)
    return plan^
