# Provenance of LAMB and Lion

What the updates of `LAMB` and `Lion` were checked against, step by step. No source code was copied or ported for the
check and no Modular source was read (`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | File | Source |
| --- | --- | --- |
| LAMB: the moments, the bias corrections, the weight decay added before the norm, the layer's ratio of norms | `lamb_core.mojo`, `adafactor.mojo` (`op_lamb_*`) | Y. You, J. Li, S. Reddi, J. Hseu, S. Kumar, S. Bhojanapalli, X. Song, J. Demmel, K. Keutzer and C.-J. Hsieh, "Large batch optimization for deep learning: training BERT in 76 minutes", *ICLR* 2020 (arXiv 1904.00962), Algorithm 2 |
| LAMB's arguments, defaults and options: the clip over every group before the moments, `trust_clip`, `always_adapt`, the ratio of one where a norm is zero; the same steps over float16 and bfloat16 tensors, each rounded to its dtype | `lamb_core.mojo`, `half_adafactor.mojo` (`LB_*`), `../core/schema/nn_optim.json` | timm's `Lamb` (Apache-2.0 and MIT notices), its behaviour as described on 2026-12-30: `timm/optim/lamb.py` |
| Float16 and bfloat16 parameters: the state in the parameter's dtype, each operation computed in float32 and rounded to it; Adafactor's order of operations and its machine epsilon by dtype | `half_optim.mojo`, `half_adafactor.mojo` | PyTorch 2.11.0 (BSD-3-Clause), read for behaviour: `torch/optim/_adafactor.py` and the other optimizers' single-tensor steps |
| Lion: the interpolated direction's sign, the decoupled weight decay, the momentum by beta2 | `ops.mojo` (`op_opt`, `OPT_LION`) | X. Chen, C. Liang, D. Huang, E. Real, K. Wang, Y. Liu, H. Pham, X. Dong, T. Luong, C.-J. Hsieh, Y. Lu and Q. V. Le, "Symbolic discovery of optimization algorithms", *NeurIPS* 2023 (arXiv 2302.06675), Algorithm 2 |
