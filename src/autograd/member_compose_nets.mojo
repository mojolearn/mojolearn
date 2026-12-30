# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN ESTIMATOR THAT IS ONE NETWORK, AS THE SESSION'S OWN OPERATIONS (lane w1106i, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md
part (f)). The recurrent estimators and the image classifier have a derivative already: the backward their own fit runs, which
is the backward of the session operations the network is made of. So a call of one in rows that require a gradient is also run
as those operations over the state's fitted numbers, and autograd/member_compose.mojo gives the caller the class's own values
with that gradient (THE VALUE, there). No formula is written here: which operations, in which order, over which fitted array.

  recurrent       LSTM / GRU / RNN regressors and classifiers    predict, predict_proba, hidden_sequence, step
      the layers of autograd/rules_recurrent.mojo `rnn_forward_options`, one session recurrent layer a layer and direction
      (autograd/ops_block_frontend.mojo `rnn_layer_ops`: OPS_RNN_SCAN, the trainer's own layer launch for launch), two
      directions side by side, the head over the final state (the forward direction's at the last step, the reverse one's at the
      first) or over every step (output='sequence'), and for a classifier the softmax, or the logistic of each label.
      In: X (samples, steps, features), and h_0, c_0 (layers x directions, samples, units) where they are tensors of the session;
      `lengths` is read, and has no gradient. Out: the answer, and of `step` the final states h_n and c_n too.
  convolutional   CNNClassifier                                  predict_proba
      its captured program's own operations (sequence/cnn_classifier_program.mojo `_forward`): the fused convolution blocks, the
      head, then the softmax, or the logistic of each label. In: X (samples, C, H, W) or (samples, C H W).

A predicted class is a place in a table: whole numbers, which carry no gradient.

CARE. Reached by a call that is taken apart alone. The fitted numbers are one read of the state's attribute, kept for the graph
(`FnNodes.member_tensors`), and the arrays are views of it. The loops are over layers, directions and blocks. State: none.
Unsafe memory operations: none."""
from core.member_schema_types import SCHEMA_VALUE_TEXT
from core.verify_c import verify_c_param_value
from sequence.exec_trait import Exec
from sequence.ops import CELL_GRU, CELL_LSTM, CELL_RNN_RELU, CELL_RNN_TANH, gates_of
from sequence.recurrent_state_run import recurrent_state_layout
from x_cnn.classifier_plane import cnnclf_run_block_plane
from autograd.cnn_block_op import OPS_CNN_CONV_BLOCK, OPS_CNN_LINEAR
from autograd.function_node import OPS_FUNCTION, OPS_FUNCTION_OUTPUT, fn_node_words
from autograd.member_node import member_attribute_text
from autograd.ops_api import (
    OPS_CONCAT, OPS_FULL, OPS_LINEAR, OPS_NARROW, OPS_PERMUTE, OPS_RESHAPE_N, OPS_SIGMOID, OPS_SOFTMAX_N, OPS_WHERE,
    OpsSession,
)
from autograd.ops_block_frontend import rnn_layer_ops

comptime _STATE_ONLY: StaticString = "{\"@state\": {\"@input\": 0}}"


struct NetInputs(Copyable, Movable):
    """The tensors of one call beside its state: 0 for one that was not given."""
    var x: Int
    var h_0: Int
    var c_0: Int
    var lengths: Int

    def __init__(out self, x: Int):
        self.x = x
        self.h_0 = 0
        self.c_0 = 0
        self.lengths = 0

    def takes(mut self, key: String, h: Int) -> Bool:
        """Array argument `key` of the call; False for one no network here reads."""
        if key == "X":
            self.x = h
        elif key == "h_0":
            self.h_0 = h
        elif key == "c_0":
            self.c_0 = h
        elif key == "lengths":
            self.lengths = h
        else:
            return False
        return True


def net_composed_form(form: String) -> Bool:
    """Whether the form `form` of a class's line (autograd/member_compose.mojo THE LINE) is this module's."""
    return form == "recurrent" or form == "convolutional"


def net_run[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], owner: String, method: String, columns: List[String], state: Int, kept: Int,
    given: NetInputs, mut made: List[Int], mut further: List[Int], mut why: String,
) raises -> Int:
    """`owner`.`method` (`columns`: the class's line, sequence/rule_rows_perceptron.mojo NETWORKS) of the tensors `given` as the network's operations over the fitted numbers of tensor `state` (`kept`: the
    library's state behind it); the answer's tensor, and in `further` those of the call's other outputs in their order. 0 where
    the network is not stated, with `why`."""
    if columns[2] == "convolutional":
        return _convolutional(s, owner + "." + columns[1], state, kept, given.x, made)
    return _recurrent(s, owner, method, columns, state, kept, given, made, further, why)


def _run[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], code: Int, hs: List[Int], ints: List[Int], mut made: List[Int]
) raises -> Int:
    """One operation of the session; its tensor is put among `made`."""
    var none = List[Float32]()
    var h = s[].op(code, hs, ints, none)
    made.append(h)
    return h


def _laid[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], h: Int, dims: List[Int], mut made: List[Int]
) raises -> Int:
    """Tensor `h` in the extents `dims`: a view."""
    var ints: List[Int] = [0]
    for k in range(len(dims)):  # small-loop(a tensor's axes)
        ints.append(dims[k])
    return _run(s, OPS_RESHAPE_N, [h], ints, made)


def _slice[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], h: Int, axis: Int, start: Int, length: Int, mut made: List[Int]
) raises -> Int:
    """`length` places of tensor `h` from `start` along `axis`: a view (autograd/ops_api.mojo `_piece`, mode 2)."""
    var ints: List[Int] = [axis, 0, 2, start, length, 1]
    return _run(s, OPS_NARROW, [h], ints, made)


def _fitted[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], path: String, state: Int, mut made: List[Int]
) raises -> Int:
    """The fitted attribute `path` of tensor `state`: one node a state and graph, read again by every later call."""
    var key = String(state) + ":" + path
    if key in s[].fnn.member_tensors:
        var known = s[].fnn.member_tensors[key][0]
        try:
            var slot = s[]._slot(known)
            if s[].fnn.record_of(slot, s[].generation[slot]) >= 0:
                return known
        except:
            pass  # (the graph that held it is gone: read again below)
    var h = _run(s, OPS_FUNCTION, [state], fn_node_words(path, String(_STATE_ONLY)), made)
    var one: List[Int] = [h]
    s[].fnn.member_tensors[key] = one^
    s[].fnn.member_classes[key] = List[String]()
    return h


def _chances[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], kept: Int, scores: Int, mut made: List[Int]
) raises -> Int:
    """A classifier's scores as probabilities along their last axis: the softmax over the classes, or the logistic of each label
    where the class says so (out_activation_)."""
    if member_attribute_text(kept, String("out_activation_")) == "logistic":
        return _run(s, OPS_SIGMOID, [scores], List[Int](), made)
    var axis: List[Int] = [s[].shapes[s[]._slot(scores)].ndim - 1]
    return _run(s, OPS_SOFTMAX_N, [scores], axis, made)


def _recurrent[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], owner: String, method: String, columns: List[String], state: Int, kept: Int,
    given: NetInputs, mut made: List[Int], mut further: List[Int], mut why: String,
) raises -> Int:
    """The recurrent estimators (module note)."""
    var shape = s[].shapes[s[]._slot(given.x)]
    if shape.ndim != 3:
        why = "X of '" + owner + "' is not (samples, steps, features)"
        return 0
    var lengths = given.lengths
    if lengths != 0 and s[].int_words[s[]._slot(lengths)]:
        # (whole numbers: the layers read their mask as float32 values, each a length of at most 2^24 steps and so exact; the
        # session's `where` of a condition that holds everywhere converts them)
        var one: List[Float32] = [Float32(1)]
        var extents = s[].shapes[s[]._slot(lengths)].dims()
        var holds = s[].op(OPS_FULL, List[Int](), extents, one)
        made.append(holds)
        lengths = _run(s, OPS_WHERE, [holds, lengths, holds], List[Int](), made)
    var n = shape.d[0]
    var steps = shape.d[1]
    var features = shape.d[2]
    var cell = CELL_LSTM if columns[4].startswith("lstm") else (CELL_GRU if columns[4].startswith("gru") else CELL_RNN_TANH)
    if cell == CELL_RNN_TANH:
        # (the member's cell is the tanh one or the relu one: NEW word 1)
        var curve = verify_c_param_value(kept, String("nonlinearity"))
        if curve.kind == SCHEMA_VALUE_TEXT and curve.text == "relu":
            cell = CELL_RNN_RELU
    var gates = gates_of(cell)
    var hidden = Int(verify_c_param_value(kept, String("hidden_size")).number)
    var layers = Int(verify_c_param_value(kept, String("num_layers")).number)
    var dirs = 2 if verify_c_param_value(kept, String("bidirectional")).number != 0.0 else 1
    var every = verify_c_param_value(kept, String("output")).text == "sequence"
    var numbers = _fitted(s, owner + "." + columns[1], state, made)
    var total = s[].shapes[s[]._slot(numbers)].count()
    # the arrays in their packing order, by the one layout function (state_dict's): the head's width is what is left
    var names = List[String]()
    var dims = List[List[Int]]()
    var counts = List[Int]()
    var named = List[Bool]()
    var body = recurrent_state_layout(gates, hidden, layers, features, 0, names, dims, counts, dirs, True, named)
    var width = dirs * hidden
    var outputs = (total - body) // (width + 1)
    if outputs < 1 or body + outputs * (width + 1) != total:
        why = "the fitted numbers of '" + owner + "' are not those of its settings and of an X of these features"
        return 0
    var flat = _laid(s, numbers, [total], made)
    var turn: List[Int] = [0, 1, 0, 2]
    var h = _run(s, OPS_PERMUTE, [given.x], turn, made)  # time first, as the layers read it
    var stepping = method == "step"
    var slots = layers * dirs
    var at = 0  # the next array's first number
    var states = List[Int]()  # of a step: the final state of each layer and direction, in their order
    var cells = List[Int]()
    var sides = List[Int]()
    for l in range(layers):  # driver-loop: over layers
        sides.clear()
        for d in range(dirs):  # driver-loop: over directions
            var k = l * dirs + d
            var arrays = List[Int]()
            for j in range(4):  # small-loop(weight_ih, weight_hh, bias_ih, bias_hh)
                ref extents = dims[4 * k + j]
                var one = _slice(s, flat, 0, at, counts[4 * k + j], made)
                at += counts[4 * k + j]
                var rows = extents[0] if j < 2 else 1
                var cols = extents[1] if j < 2 else extents[0]
                arrays.append(_laid(s, one, [rows, cols], made))
            var h0 = _initial(s, given.h_0, k, slots, n, hidden, made)
            var c0 = _initial(s, given.c_0, k, slots, n, hidden, made) if cell == CELL_LSTM else 0
            var got = rnn_layer_ops(s, cell, h, arrays[0], arrays[1], arrays[2], arrays[3], h0, c0, lengths, d == 1,
                                    stepping)
            for j in range(len(got)):  # small-loop(the outputs, and of a step h_n and c_n)
                if got[j] != 0:
                    made.append(got[j])
            sides.append(got[0])
            if stepping:
                states.append(got[1])
                cells.append(got[2])
        var side: List[Int] = [2]
        h = sides[0] if dirs == 1 else _run(s, OPS_CONCAT, sides, side, made)
    if method == "hidden_sequence":
        return _run(s, OPS_PERMUTE, [h], turn, made)
    var top = h  # what the head reads
    if not every:
        # PyTorch's h_n of the top layer: each direction's state after the last step it walked, side by side
        var ends = List[Int]()
        for d in range(dirs):  # small-loop(the directions)
            var end = _slice(s, sides[d], 0, steps - 1 if d == 0 else 0, 1, made)
            ends.append(_laid(s, end, [n, hidden], made))
        var across: List[Int] = [1]
        top = ends[0] if dirs == 1 else _run(s, OPS_CONCAT, ends, across, made)
    var weight = _slice(s, flat, 0, body, outputs * width, made)
    weight = _laid(s, weight, [outputs, width], made)
    var bias = _slice(s, flat, 0, body + outputs * width, outputs, made)
    bias = _laid(s, bias, [1, outputs], made)
    var plain: List[Int] = [0, 1]  # no activation; the weight is (outputs, inputs)
    var answer = _run(s, OPS_LINEAR, [top, weight, bias], plain, made)
    if columns[4].endswith("classes"):
        answer = _chances(s, kept, answer, made)
    if every:
        answer = _run(s, OPS_PERMUTE, [answer], turn, made)  # (samples, steps, outputs)
    if stepping:
        further.append(_stacked(s, states, n, hidden, made))
        if cell == CELL_LSTM:
            further.append(_stacked(s, cells, n, hidden, made))
    return answer


def _initial[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], given: Int, k: Int, slots: Int, n: Int, hidden: Int, mut made: List[Int]
) raises -> Int:
    """Row `k` of an initial state (layers x directions, samples, units) as (samples, units); 0 where none was given."""
    if given == 0:
        return 0
    var whole = _laid(s, given, [slots, n, hidden], made)
    var one = _slice(s, whole, 0, k, 1, made)
    return _laid(s, one, [n, hidden], made)


def _stacked[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], states: List[Int], n: Int, hidden: Int, mut made: List[Int]
) raises -> Int:
    """The final states of every layer and direction as one (layers x directions, samples, units) tensor."""
    var rows = List[Int]()
    for k in range(len(states)):  # small-loop(the layers' directions)
        rows.append(_laid(s, states[k], [1, n, hidden], made))
    var first: List[Int] = [0]
    return rows[0] if len(rows) == 1 else _run(s, OPS_CONCAT, rows, first, made)


def _convolutional[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], path: String, state: Int, kept: Int, x: Int, mut made: List[Int]
) raises -> Int:
    """CNNClassifier's probabilities (module note)."""
    var image = verify_c_param_value(kept, String("input_shape"))
    var widths = verify_c_param_value(kept, String("conv_channels"))
    var kernel = Int(verify_c_param_value(kept, String("kernel_size")).number)
    var pool = Int(verify_c_param_value(kept, String("pool_size")).number)
    var channels = Int(image.numbers[0])
    var high = Int(image.numbers[1])
    var wide = Int(image.numbers[2])
    var n = s[].shapes[s[]._slot(x)].d[0]
    var h = _laid(s, x, [n, channels, high, wide], made)
    var blocks = len(widths.numbers)
    var first = _fitted(s, path, state, made)
    var none = List[Int]()
    for j in range(blocks):  # driver-loop: over the convolution blocks
        var out_channels = Int(widths.numbers[j])
        var weight = _item(s, first, 2 * j, [out_channels, channels, kernel, kernel], made)
        var bias = _item(s, first, 2 * j + 1, [1, out_channels], made)
        # (the class's own rule: 'same' padding, and a pool where the plane holds a window)
        var plane = cnnclf_run_block_plane(high, wide, kernel, pool)
        var words: List[Int] = [kernel // 2, 1 if plane.pools else 0, pool]
        h = _run(s, OPS_CNN_CONV_BLOCK, [h, weight, bias], words, made)
        channels = out_channels
        high = plane.h
        wide = plane.w
    var inputs = channels * high * wide
    h = _laid(s, h, [n, inputs], made)
    var head = _item(s, first, 2 * blocks, List[Int](), made)
    var outputs = s[].shapes[s[]._slot(head)].count() // inputs
    head = _laid(s, head, [outputs, inputs], made)
    var offset = _item(s, first, 2 * blocks + 1, [1, outputs], made)
    var scores = _run(s, OPS_CNN_LINEAR, [h, head, offset], none, made)
    return _chances(s, kept, scores, made)


def _item[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], first: Int, j: Int, dims: List[Int], mut made: List[Int]
) raises -> Int:
    """Item `j` of the list attribute whose node answered `first` (output j + 1 of it: autograd/member_rule_kit.mojo
    `member_items`), laid out as `dims` where they are given."""
    var h = first
    if j > 0:
        var number: List[Int] = [j + 1]
        h = _run(s, OPS_FUNCTION_OUTPUT, [first], number, made)
    return h if len(dims) == 0 else _laid(s, h, dims, made)
