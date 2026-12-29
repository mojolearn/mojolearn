# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A BLOCK FED TOKEN BY TOKEN, DIFFERENTIATED AS THE WHOLE SEQUENCE (lane w1106i, 2026-12-29;
docs/plans/SCIENTIFIC_COMPOSITION.md part (f.c)). `step`, `forward` given a state, and a decode session's `step`, `decode` and
`forward` of the Mamba and Transformer blocks answer what the block's `forward` answers for the tokens that follow the ones the
state has seen. The block has a backward of that forward, from an empty state (autograd/member_rules_nets.mojo), and it is the
rule here: the tokens fed to a state in this graph are kept, and a call whose tokens, or any the state has seen, require a
gradient is also run as

    y = forward(every token fed so far, in one sequence)[the last ones]

whose gradient reaches the earlier tokens too, through everything the state carried. autograd/member_compose.mojo gives the
caller the call's own values with that gradient (THE VALUE, there). An answer whose state has seen tokens that require a gradient
is never a constant: before, such a step on a token without one ended the earlier tokens' gradient without a word.

WHICH TOKENS A STATE HAS SEEN is known for a state that `allocate_state` answered in this graph, and is written down at each call
that feeds it: `FnNodes.member_tensors`, under "fed:" and the state's tensor: the block, the state a decode session writes back
to (0: none), then the tokens. A session starts with a copy of its state's list (`decode_session`), and `sync_state` and
`close` write its own back, as they write the state itself; `load_state` reads the state's again. A state of any other origin
has no list, and a gradient through it is refused in words that say so. The lists of a graph that is gone are dropped at the
next graph's first `allocate_state`.

THE COST. A graph that records pays, a token, the backward of the sequence so far: a sequence whose tokens are all known costs
one `forward`, which is the same gradient. A call where nothing requires a gradient runs what it ran before and writes one
list entry. The loops are over the calls that fed the state. State: the entries named above. Unsafe memory operations: none."""
from sequence.exec_trait import Exec
from autograd.function_node import OPS_FUNCTION, fn_node_words
from autograd.ops_api import OPS_CONCAT, OPS_NARROW, OPS_RESHAPE_N, OpsSession

#: the classes, and the methods that feed, open, write back or read a state
comptime BLOCKS_FED: StaticString = """
Mamba1Block,Mamba2Block,Mamba3Block,TransformerBlock|allocate_state,step,forward,decode_session
Mamba1DecodeSession,Mamba2DecodeSession,Mamba3DecodeSession,TransformerDecodeSession|step,decode,forward,sync_state,load_state,close
"""
#: the first token's place in a list: after the block and the state written back to
comptime _TOKENS = 2
comptime _FORWARD: StaticString = "{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}}"


struct BlockFed(Movable):
    """What one call answered of a gradient: `last`, the tensor whose gradient the answer has (0: none), or `why` it has none
    although one is needed ("": none is)."""
    var last: Int
    var why: String

    def __init__(out self):
        self.last = 0
        self.why = String("")


def _key(state: Int) -> String:
    return String("fed:") + String(state)


def _put[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], state: Int, var fed: List[Int]
):
    s[].fnn.member_tensors[_key(state)] = fed^
    s[].fnn.member_classes[_key(state)] = List[String]()


def members_forget[E: Exec & Movable & Deinitable](s: Pointer[OpsSession[E], MutUntrackedOrigin], fed: Bool) raises:
    """Drop the lists of this module (`fed`), or every other entry of the two dictionaries (autograd/member_compose.mojo
    `_members`), each when it finds one of its own whose graph is gone."""
    var gone = List[String]()
    for item in s[].fnn.member_tensors.items():  # small-loop(the session's entries, once a graph)
        if item.key.startswith("fed:") == fed:
            gone.append(item.key.copy())
    for k in range(len(gone)):  # small-loop(as above)
        _ = s[].fnn.member_tensors.pop(gone[k])
        _ = s[].fnn.member_classes.pop(gone[k])


def _fed_of[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], state: Int
) raises -> List[Int]:
    """The list of state tensor `state`, empty where it has none."""
    var none = List[Int]()
    var key = _key(state)
    if key in s[].fnn.member_tensors:
        return s[].fnn.member_tensors[key].copy()
    return none^


def _asks[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], fed: List[Int], x: Int
) -> Bool:
    """Whether the tokens `x`, or any of the list `fed`, require a gradient; a token whose tensor was freed asks nothing here
    (the sequence that would hold it is refused by its handle)."""
    for k in range(_TOKENS, len(fed) + 1):  # small-loop(the calls that fed the state, and this one)
        try:
            var slot = s[]._slot(fed[k] if k < len(fed) else x)
            if not s[].int_words[slot] and s[].tape.requires_grad(s[].tensors[slot]):
                return True
        except:
            continue
    return False


def blocks_fed[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], owner: String, method: String, hs: List[Int], pi: Int, first: Int,
    outs: List[Int], now: Int, mut made: List[Int],
) raises -> BlockFed:
    """The call `owner`.`method` that plan `pi` ran on the tensors `hs`: its state's list kept (module note), and the tensor
    whose gradient its answer `first` has. `now`: 1 + the place in `outs` of the object the call changed (0: none)."""
    var answer = BlockFed()
    # (everything read of the plan here: the operations below may add plans, and move the list that holds this one)
    var self_at = 0
    var x = 0
    for k in range(len(s[].fnn.plans[pi].array_keys)):  # small-loop(the call's arrays: the object and the tokens)
        var i = s[].fnn.plans[pi].array_inputs[k]
        if i < 0 or i >= len(hs):
            continue
        if s[].fnn.plans[pi].array_keys[k] == "@state":
            self_at = hs[i]
        elif s[].fnn.plans[pi].array_keys[k] == "X" or s[].fnn.plans[pi].array_keys[k] == "x":
            x = hs[i]
    var state = 0  # the state given beside the tokens
    if len(s[].fnn.plans[pi].member.lent) > 0:
        state = hs[s[].fnn.plans[pi].member.lent[0].input]
    if self_at == 0:
        return answer^
    if method == "allocate_state":
        # (the one entry without a state's number: the last state made. Its graph is gone: so are all the lists')
        var latest = String("fed:")
        if latest in s[].fnn.member_tensors:
            try:
                _ = s[]._slot(s[].fnn.member_tensors[latest][0])
            except:
                members_forget(s, True)
        var made_here: List[Int] = [first]
        s[].fnn.member_tensors[latest] = made_here^
        s[].fnn.member_classes[latest] = List[String]()
        var empty: List[Int] = [self_at, 0]
        _put(s, first, empty^)
        return answer^
    var on_block = owner.endswith("Block")
    if method == "decode_session":
        if state != 0:
            var fed = _fed_of(s, state)
            if len(fed) >= _TOKENS:
                fed[1] = state  # (the state keeps its own list: it holds what it held until the session writes it back)
                _put(s, first, fed^)
        return answer^
    if on_block and state == 0:
        return answer^  # (a forward from an empty state: its own rule, autograd/member_rules_nets.mojo)
    var holder = state if on_block else self_at
    var after = holder if on_block or now < 1 else outs[now - 1]  # (a session that changed is the call's answer)
    var fed = _fed_of(s, holder)
    if method == "sync_state" or method == "close":
        if len(fed) >= _TOKENS:
            if fed[1] != 0:
                var back = fed.copy()
                back[1] = 0
                _put(s, fed[1], back^)
            _put(s, after, fed^)
        return answer^
    if method == "load_state":
        if len(fed) >= _TOKENS and fed[1] != 0:
            var again = _fed_of(s, fed[1])
            if len(again) >= _TOKENS:
                again[1] = fed[1]
                _put(s, after, again^)
                return answer^
            var unknown = List[Int]()
            _put(s, after, unknown^)
        return answer^
    if x == 0:
        return answer^
    if not _asks(s, fed, x):
        if len(fed) >= _TOKENS:
            fed.append(x)
            _put(s, after, fed^)
        return answer^
    if len(fed) < _TOKENS:
        answer.why = ("the state was not made by the block's allocate_state in this graph, so the tokens it has seen are not "
                      + "known: the block's forward of the whole sequence, without a state, has the gradient")
        return answer^
    fed.append(x)
    var block = fed[0]
    _put(s, after, fed.copy())
    # the tokens in one sequence: a step's (batch, width) is one place of (batch, 1, width)
    var none = List[Float32]()
    var pieces = List[Int]()
    var length = 0
    var last = 0
    for k in range(_TOKENS, len(fed)):  # driver-loop: over the calls that fed the state
        var shape = s[].shapes[s[]._slot(fed[k])]
        var h = fed[k]
        last = 1
        if shape.ndim == 2:
            var ints: List[Int] = [0, shape.d[0], 1, shape.d[1]]
            h = s[].op(OPS_RESHAPE_N, [h], ints, none)
            made.append(h)
        elif shape.ndim == 3:
            last = shape.d[1]
        else:
            answer.why = String("the tokens are not (batch, length, width)")
            return answer^
        length += last
        pieces.append(h)
    var axis: List[Int] = [1]
    var whole = pieces[0]
    if len(pieces) > 1:
        whole = s[].op(OPS_CONCAT, pieces, axis, none)
        made.append(whole)
    var name = owner.copy() if on_block else String(owner[byte=:owner.find("DecodeSession")]) + "Block"
    var y = s[].op(OPS_FUNCTION, [block, whole], fn_node_words(name + ".forward", String(_FORWARD)), none)
    made.append(y)
    # (a block answers (batch, length, width), or its rows: laid out as the first before the last places are taken)
    var shape = s[].shapes[s[]._slot(whole)]
    var ints: List[Int] = [0, shape.d[0], shape.d[1], shape.d[2]]
    y = s[].op(OPS_RESHAPE_N, [y], ints, none)
    made.append(y)
    if length > last:
        var piece: List[Int] = [1, 0, 2, length - last, last, 1]
        y = s[].op(OPS_NARROW, [y], piece, none)
        made.append(y)
    var own = s[].shapes[s[]._slot(first)]
    var like: List[Int] = [0]
    for k in range(own.ndim):  # small-loop(a tensor's axes)
        like.append(own.d[k])
    y = s[].op(OPS_RESHAPE_N, [y], like, none)
    made.append(y)
    answer.last = y
    return answer^
