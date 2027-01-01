# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HOST DOOR'S TABLE (audit w1185a, 2026-12-30; AGENTS.md "Where a body lives: a change rebuilds and reverifies only
what it reaches"): the operations of the one entry through which a library that is not the front runs a body of
core/member_host_door.mojo. The bodies are compiled by the front alone (core/host_door_entry.mojo); every other
caller imports the wrappers of core/host_door_api.mojo and core/host_door_make_api.mojo, which a split build stages
as calls through this entry, so an edit of the door rebuilds the front and no unit.

RESOLVED ONCE. The entry's address is read from the late-bound slot (core/member_late_entry.mojo, HOSTDOOR_LATE_KEY)
when a state's record is made (core/host_door_ref.mojo `host_door_ref`: core/member_host_make.mojo `_made_record`,
core/member_host_rules.mojo `member_host_record`) and kept in the record (`MemberSchemaRecord.door`). Every later call
of that state, in a loop over folds, candidates, members or chain links, is one compare of the record's word and one
indirect call over an envelope on the caller's frame: no slot, no lock, no scan, no heap.

A REQUEST. `operation` the number below; the addresses name the caller's own values, which the body reads and writes
where they lie (no copy); the ints are the scalars. An answer that is a value is moved into the caller's value at its
address. A refusal is raised in the caller in the body's own words (core/native_descriptor_call.mojo).

    operation                  addresses                                              ints
    HOST_DOOR_FIT              plan, record, call, keys, values, kept                 -
    HOST_DOOR_PARTIAL_FIT      plan, record, call, keys, values, kept                 -
    HOST_DOOR_APPLY            plan, record, call                                     operation, x_inout
    HOST_DOOR_CALL             plan, record, call, keys, values, second, result       operation, x_inout, outputs_decided
    HOST_DOOR_CALL_RESULT      plan, record, call, keys, values, kept                 operation, list_cut, devices_run,
                                                                                      answers_there
    HOST_DOOR_ADMIT_CALL       plan, record, call, keys, values, result               operation
    HOST_DOOR_FIT_RESULT       plan, record, call, keys, values, kept, result         stays
    HOST_DOOR_FIT_SPARSE_RESULT plan, record, call, keys, values, kept, result        -
    HOST_DOOR_FIT_CHECKS       record                                                 operation
    HOST_DOOR_OUTPUTS_SIZED    plan, record, the answer (List[Int])                   state, operation, query, rows,
                                                                                      features, targets, steps
    HOST_DOOR_FEATURE_NAMES    plan, record, keys, values, the answer (ResultArray)   state
    HOST_DOOR_CLONE            record, the answer (MemberNamed)                       -
    HOST_DOOR_ATTRIBUTE_STATE  plan, record, the estimator, the answer (MemberNamed)  state, which, item
    HOST_DOOR_CW_CODES_SPEC    value, labels, names, the answer (List[Float64])       -
    HOST_DOOR_FIT_OF_SET       plan, record, call, keys, values, kept                 the set of nested fits (its address)

A Bool travels as 1 or 0. A NEW OPERATION is appended (a number is never reused), with its wrapper in one of the two
files above and its answer in core/host_door_entry.mojo: the front and the libraries that import this leaf rebuild,
which is what an added operation of any table costs. A leaf: it imports nothing."""

#: the entry's key in the late-bound slot (the keys below zero name no family: -1001 .. -1009 are taken, each beside
#: its own entry: core/nested_start.mojo NESTED_START_LATE_KEY is the last). Named apart from the operations below:
#: tools/ops/check_hand_numbers.py reads every HOST_DOOR_ word beside HOST_DOOR_OPERATIONS as a code of that table
comptime HOSTDOOR_LATE_KEY = -1010

comptime HOST_DOOR_FIT = 1
comptime HOST_DOOR_PARTIAL_FIT = 2
comptime HOST_DOOR_APPLY = 3
comptime HOST_DOOR_CALL = 4
comptime HOST_DOOR_CALL_RESULT = 5
comptime HOST_DOOR_ADMIT_CALL = 6
comptime HOST_DOOR_FIT_RESULT = 7
comptime HOST_DOOR_FIT_SPARSE_RESULT = 8
comptime HOST_DOOR_FIT_CHECKS = 9
comptime HOST_DOOR_OUTPUTS_SIZED = 10
comptime HOST_DOOR_FEATURE_NAMES = 11
comptime HOST_DOOR_CLONE = 12
comptime HOST_DOOR_ATTRIBUTE_STATE = 13
comptime HOST_DOOR_CW_CODES_SPEC = 14
comptime HOST_DOOR_FIT_OF_SET = 15
#: one more than the last operation: the count a resolved entry's word carries (core/entry_table.mojo `entry_ref_word`)
comptime HOST_DOOR_OPERATIONS = 16
