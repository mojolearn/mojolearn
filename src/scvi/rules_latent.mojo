# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SCVI's LATENT MEAN IN THE COUNTS (lane w1250), answered by x_prep/rule_rows_genes.mojo: get_latent_representation's answer with give_mean is
its encoder's (autograd/scvi_model.mojo `_fc`, `_head`), a network of the cells,

  h = log(1 + x);  a layer: h = relu(N(h W + b)), N the batch norm at its running statistics, (y - m) / sqrt(v + eps) g + s, and the
  layer norm, (y - mean) / sqrt(var + eps), each where the settings ask for it;  the answer h W + b by the head of the mean

with the fitted numbers of params_, cut by core/scvi_types.mojo ScviLayout, the one layout of that vector. A corner of relu has the slope 0.
NO RULE: a sample (give_mean=False), a logistic-normal latent space, whose mean averages draws, and the variances of return_dist.

CARE: once per node, output and set of shapes; a recorded call reads the model's numbers once. State: none. Unsafe memory operations:
none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_rows import _column, _row
from autograd.function_rule_state import RuleStatement, stated_checked_by_size
from autograd.function_rule_steps import _counting
from core.scvi_types import SCVI_BN_EPS, SCVI_LN_EPS, ScviConfig, ScviLayout, ScviSlot


def _place(call: RuleCall, name: String, default: Int, choices: List[String]) raises -> Int:
    """The place of a text setting among its choices."""
    var said = call.text(name, choices[default])
    for k in range(len(choices)):  # small-loop(at most four names)
        if choices[k] == said:
            return k
    return default


def _settings(call: RuleCall, genes: Int) raises -> ScviConfig:
    """The model's description, as scvi/scvi_schema.mojo `scvi_member_config` makes it of the settings."""
    var norms: List[String] = [String("none"), String("encoder"), String("decoder"), String("both")]
    var spreads: List[String] = [String("gene"), String("gene-batch"), String("gene-label"), String("gene-cell")]
    var laws: List[String] = [String("zinb"), String("nb"), String("poisson")]
    var batch_norm = _place(call, String("use_batch_norm"), 3, norms)
    var layer_norm = _place(call, String("use_layer_norm"), 0, norms)
    var ints: List[Int] = [
        genes, _shown(call, String("#whole n_batch_")), _shown(call, String("#whole n_labels_")),
        call.whole("n_hidden", 128), call.whole("n_latent", 10), call.whole("n_layers", 1),
        _place(call, String("dispersion"), 0, spreads), _place(call, String("gene_likelihood"), 0, laws), 0,
        1 if call.truth("use_observed_lib_size", True) else 0, 1 if call.truth("encode_covariates", False) else 0,
        1 if call.truth("deeply_inject_covariates", True) else 0,
        1 if (batch_norm == 1 or batch_norm == 3) else 0, 1 if batch_norm >= 2 else 0,
        1 if (layer_norm == 1 or layer_norm == 3) else 0, 1 if layer_norm >= 2 else 0,
    ]
    var floats: List[Float64] = [0.0]
    return ScviConfig(ints, floats)


def _shown(call: RuleCall, name: String) -> Int:
    var at = call.at(name)
    return Int(call.values[at].numbers[0]) if at >= 0 and len(call.values[at].numbers) == 1 else 1


def latent_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """The model's numbers; False: no rule for these arguments."""
    var x = call.array("X")
    if x < 0 or call.in_shapes[x].ndim != 2 or call.out_shape.ndim != 2 or not call.truth("give_mean", True):
        return False
    if call.text("latent_distribution", String("normal")) != "normal":
        return False
    var total = ScviLayout(_settings(call, call.in_shapes[x].d[1])).total
    names.append(String("params_"))
    dims.append([total])
    return total > 0


def _part(mut s: RuleStatement, slot: ScviSlot) raises -> Int:
    return s.p.reshape(s.p.narrow(s.others[0], 0, slot.offset, slot.count()), [slot.rows, slot.cols])


def latent_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    var n = s.p.dim(x, 0)
    var cfg = _settings(call, s.p.dim(x, 1))
    var lay = ScviLayout(cfg)
    var beside = -1  # the batch of each cell as a row of 0 and 1, where the encoder reads it
    if cfg.cov() > 0 and cfg.encode_cov:
        var codes = s.arg(String("batch"))
        var told = _column(s, codes) if codes >= 0 else s.p.full([n, 1], Float32(0))
        beside = s.hold(s.p.compare(RULE_EQ, told, _row(s, _counting(s.p, cfg.batches))))
    var h = s.formula(String("log(x+1)"), [String("x")], [x])
    var at = 0
    for i in range(cfg.layers):  # driver-loop: over encoder layers (model structure)
        if beside >= 0 and (i == 0 or cfg.deep_inject):
            h = s.p.join([h, beside], 1)
        var y = s.p.add(s.p.matmul(h, _part(s, lay.slots[at])), _part(s, lay.slots[at + 1]))
        at += 2
        if cfg.bn_enc:
            y = s.formula(String("(y-m)/sqrt(v+e)*g+b"),
                          [String("y"), String("m"), String("v"), String("e"), String("g"), String("b")],
                          [y, _part(s, lay.slots[at + 2]), _part(s, lay.slots[at + 3]), s.constant(Float64(SCVI_BN_EPS)),
                           _part(s, lay.slots[at]), _part(s, lay.slots[at + 1])])
            at += 4
        if cfg.ln_enc:
            var apart = s.p.sub(y, s.mean(y, [1]))
            var spread = s.mean(s.p.mul(apart, apart), [1])
            y = s.formula(String("a/sqrt(v+e)"), [String("a"), String("v"), String("e")], [apart, spread, s.constant(Float64(SCVI_LN_EPS))])
        h = s.formula(String("where(gt(y,0),y,0)"), [String("y")], [y])
    var made = s.p.add(s.p.matmul(h, _part(s, lay.slots[at])), _part(s, lay.slots[at + 1]))
    stated_checked_by_size(s, made, s.answer)
    return made
