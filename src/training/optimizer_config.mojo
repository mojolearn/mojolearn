# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native public optimizer configuration and parameter-name decisions."""


@fieldwise_init
struct OptimizerConstructorStart(Copyable, ImplicitlyCopyable, Movable):
    var kind: Int
    var accumulation: Int
    var beta1: Float64
    var beta2: Float64
    var nesterov: Bool
    var maximize: Bool

    def name(self) -> String:
        return String("SGD") if self.kind == 0 else (String("Adam") if self.kind == 1 else String("AdamW"))


@fieldwise_init
struct OptimizerConstructorConfig(Copyable, ImplicitlyCopyable, Movable):
    var kind: Int
    var accumulation: Int
    var lr: Float64
    var beta1: Float64
    var beta2: Float64
    var eps: Float64
    var weight_decay: Float64
    var momentum: Float64
    var dampening: Float64
    var nesterov: Bool
    var maximize: Bool

    def name(self) -> String:
        return String("SGD") if self.kind == 0 else (String("Adam") if self.kind == 1 else String("AdamW"))

    def validate(self) raises:
        optimizer_validate_accumulation(self.kind, self.accumulation)
        if self.kind == 0 and self.nesterov:
            optimizer_validate_nesterov_momentum(self.momentum)
            optimizer_validate_nesterov_dampening(self.dampening)


def optimizer_validate_accumulation(kind: Int, accumulation: Int) raises:
    if accumulation < 1 or (accumulation & (accumulation - 1)) != 0:
        var name = String("SGD") if kind == 0 else (String("Adam") if kind == 1 else String("AdamW"))
        raise Error("ValueError: mojolearn." + name + ": accumulation_steps must be a power of two >= 1")


def optimizer_validate_nesterov_momentum(momentum: Float64) raises:
    if momentum == 0.0:
        raise Error("ValueError: mojolearn.SGD: nesterov=True needs momentum > 0 and dampening == 0")


def optimizer_validate_nesterov_dampening(dampening: Float64) raises:
    if dampening != 0.0:
        raise Error("ValueError: mojolearn.SGD: nesterov=True needs momentum > 0 and dampening == 0")


# (lane w662: `optimizer_parameter_names` / `optimizer_parameter_update`, the old door's set_params key list, which
# named the removed `lr_schedule`, deleted: no Mojo caller in the tree (rg optimizer_parameter_ under src/ at
# 39dcd3ae75 finds only these definitions); recoverable at 39dcd3ae75)


def optimizer_profile_available(available: Bool, profile: String) raises:
    if not available:
        # names the profile, as the trainer refusal did before 7109a1204d moved it into Mojo
        raise Error("NotImplementedError: mojolearn optimizer: numeric profile '" + profile
            + "' has not passed its training gates and is refused for training")


def optimizer_keyword_refusal(key: String, where: String) raises:
    """The fixed public keyword policy, independent of Python module dictionaries."""
    if key == "dropout":
        raise Error("NotImplementedError: mojolearn." + where + ": " + "dropout is not an optimizer option. Use `Generator(seed).dropout(x, p)`, and `Generator.dropout_backward(dy, key)` for its gradient.")
    if key == "distributed" or key == "world_size" or key == "rank":
        raise Error("NotImplementedError: mojolearn." + where + ": " + "distributed training is not an optimizer option: average the replicas' gradients with step_all_reduce(replica_grads, world_size=...), after join(address, ranks, world_size) when the replicas run in several processes")
    if key == "amsgrad":
        raise Error("TypeError: mojolearn." + where + ": " + key + "= is not supported. Leave amsgrad=False")
    if key == "foreach":
        raise Error("TypeError: mojolearn." + where + ": " + key + "= is not supported: it chooses how PyTorch runs the call, not its result. Leave foreach unset")
    if key == "fused":
        raise Error("TypeError: mojolearn." + where + ": " + key + "= is not supported: it chooses how PyTorch runs the step. Leave fused unset")
    if key == "capturable":
        raise Error("TypeError: mojolearn." + where + ": " + key + "= is not supported: it is for PyTorch's CUDA graph capture. Leave capturable unset")
    if key == "differentiable":
        raise Error("TypeError: mojolearn." + where + ": " + key + "= is not supported: a step is not differentiated. Leave differentiable unset")
    if key == "params_groups" or key == "param_groups":
        # lane nn-blocks-pg (2026-11-25): parameter groups are supported, spelled as torch.optim spells them
        raise Error("TypeError: mojolearn." + where + ": " + key + "= is not a keyword: pass the parameter groups as "
            + "`params`, a list of dicts with 'params' and per-group options, as torch.optim takes them")
    if key == "weight":
        raise Error("TypeError: mojolearn." + where + ": " + key + "= is not supported here: this call takes no per-class weights. Leave weight unset")
    if key == "size_average":
        raise Error("TypeError: mojolearn." + where + ": " + key + "= is not supported: PyTorch deprecated it in favor of `reduction`. Pass reduction='mean' or reduction='sum'")
    if key == "reduce":
        raise Error("TypeError: mojolearn." + where + ": " + key + "= is not supported: PyTorch deprecated it in favor of `reduction`. Pass reduction='none' for one loss per row")
    # `device=` is a public keyword of SGD, Adam, AdamW, clip_grad_norm_ and
    # cross_entropy (lane vdf-seq / vdf-linalg, 2026-11-24): it never reaches
    # the keyword dictionary, so its refusal by name is deleted.
    if key == "dtype":
        raise Error("TypeError: mojolearn." + where + ": " + key + "= is not supported: parameters, gradients and state are float32")
    raise Error("TypeError: mojolearn." + where + ": unexpected keyword " + key + "=. Only the documented "
        + "parameters are taken")


def optimizer_beta_shape(rank: Int, count: Int) raises:
    if rank != 1 or count != 2:
        raise Error("ValueError: betas must be a pair (beta1, beta2)")
