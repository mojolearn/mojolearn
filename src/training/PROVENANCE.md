# Provenance of the neural fits' options

What lane w1047 took from reference libraries, for behaviour only. No source text of another library was copied, and no
Modular source was read (`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | File | Source |
| --- | --- | --- |
| Label-indicator targets: one logistic output a label, the binary log loss summed over the labels, `predict`'s indicator, `score` as subset accuracy | `mlp_member.mojo`, `x_cnn/cnn_member.mojo` | scikit-learn 1.9.1 (BSD-3-Clause), the documentation and behaviour of `MLPClassifier` |
| `cross_entropy(reduction='none')`: each row's gradient of its own loss | `autograd/ce_classes_call.mojo` | PyTorch 2.11.0 (BSD-3-Clause), the documentation of `torch.nn.functional.cross_entropy` |
| `cross_entropy` with a floating target (lane w1088): class probabilities, `label_smoothing`, `weight`, the mean over the rows | `autograd/ce_classes_body.mojo` `slo_soft_cross_entropy` | PyTorch 2.11.0 (BSD-3-Clause), the documentation of `torch.nn.CrossEntropyLoss` |
| `clip_grad_norm_` with any `norm_type`: the norm of the tensors' norms | `autograd/clip_norm_call.mojo` | PyTorch 2.11.0, the documentation of `torch.nn.utils.clip_grad_norm_` |
| Adafactor of three and more dimensions: the last two are factored, the leading ones are a stack of matrices | `sequence/adafactor.mojo` | N. Shazeer and M. Stern, "Adafactor: Adaptive Learning Rates with Sublinear Memory Cost", 2018; the behaviour of `torch.optim.Adafactor` and of transformers 5.17.0's (Apache-2.0) `Adafactor` |
| The scores of a sampled generation: the logits after temperature, `top_k` and `top_p` | `transformer/generation_policy_impl.mojo` | transformers 5.17.0, the documentation of `GenerationConfig` and `generate(output_scores=True)` |
