# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""What became of the pins a call offered (THE PIN RULE at `MemberCall.pin`, core/abi/abi_core.mojo)."""
from core.abi.abi_core import MemberCall


def member_pin_settle(mut call: MemberCall) -> Int:
    """After a call that offered a pin token in `call.pin` (THE PIN RULE at
    `MemberCall.pin`): 1 when the member's cache took that call's reference
    (`call.pin_kept` nonzero), else 0. Read it after the call whether it
    returned or raised. The call then offers nothing; a caller that makes
    another call over the same pinned X writes the token again, backed by
    another reference it took at UNPACK (one reference per offering call: a
    member may take each one)."""
    var taken = 1 if call.pin != 0 and call.pin_kept != 0 else 0
    call.pin = 0
    call.pin_kept = 0
    return taken


def member_y_pin_settle(mut call: MemberCall) -> Int:
    """`member_pin_settle` for `call.y_pin` (THE PER-INPUT PINS at
    `MemberCall.y_pin`): 1 when the member's cache took that reference."""
    var taken = 1 if call.y_pin != 0 and call.y_pin_kept != 0 else 0
    call.y_pin = 0
    call.y_pin_kept = 0
    return taken


def member_weights_pin_settle(mut call: MemberCall) -> Int:
    """`member_pin_settle` for `call.weights_pin`: 1 when the member's cache
    took that reference."""
    var taken = 1 if call.weights_pin != 0 and call.weights_pin_kept != 0 else 0
    call.weights_pin = 0
    call.weights_pin_kept = 0
    return taken


def member_pins_offered(call: MemberCall) -> Bool:
    """Any of the three tokens (X, y, weights) is offered on `call`."""
    return call.pin != 0 or call.y_pin != 0 or call.weights_pin != 0
