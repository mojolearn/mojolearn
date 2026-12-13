#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The REFERENCE half of the imaging end-to-end harness (lane imaging-e2e-1, 2026-11-29): real imaging models
built from their own sources, exported to ONNX, and run by PyTorch on a fixed seeded input. Test tooling under
tools/, never product code: nothing here is imported by mojolearn, and the Mojolearn half
(tools/e2e/imaging/run_mojolearn.py) never imports torch.

Run it with the venv that has torch, torchvision, torchxrayvision and onnx (on this laptop
~/mojolearn-evidence/onnx-coverage-20261129/venv):

    ~/mojolearn-evidence/onnx-coverage-20261129/venv/bin/python tools/e2e/imaging/export_reference.py \
        --out ~/mojolearn-evidence/imaging-e2e-20261129/ref

Models (one unit each; --models picks some, --list prints them):
  mirai_encoder, mirai_aggregator_{GlobalMaxPool,Simple_AttentionPool,GlobalAvgPool}, mirai_full
      Mirai (github.com/yala/Mirai, --mirai-src) built from its code with random init, as
      onnx-coverage-20261129/export_mirai.py does (same three shims; no snapshot is loaded). Real image size
      2048 x 1664 (configs: img_size [1664, 2048] is width, height).
  sybil
      Sybil's network (--sybil-src sybil/models/sybil.py SybilNet): the torchvision r3d_18 encoder without its
      pool and fc, MultiAttentionPool, the cumulative hazard head; random init (torchvision's r3d_18 is built with
      weights=None in place of the pretrained=True download; no Sybil checkpoint is ever loaded). Input REDUCED
      from Sybil's (1, 3, 200, 256, 256) to (1, 3, 64, 128, 128) (--full-shapes keeps 200 x 256 x 256): a 3-D
      program at the real size holds tens of GB of activations on the host column.
  xrv_densenet121_all, xrv_resnet50_all
      torchxrayvision's own models with their REAL weights (the library downloads and caches them itself), on a
      seeded input in xrv's [-1024, 1024] range, at their real sizes 224 and 512.
  r3d_18
      torchvision's video ResNet with its REAL KINETICS400_V1 weights (torchvision downloads them itself; if the
      download fails, seeded random init, stated in the row), input (1, 3, 16, 112, 112).
  nnunet_3d, nnunet_2d, totalseg_3d
      dynamic_network_architectures PlainConvUNet configured as nnU-Net v2's default planner configures it
      (experiment_planning/experiment_planners/default_experiment_planner.py:50-65, 270-296: 32 base features, max
      320 (3-D) / 512 (2-D), kernels 3, stride-2 convolutions down to a 4-voxel bottleneck edge
      (network_topology.py:30-100, ported below for isotropic spacing), two convolutions per stage, conv bias,
      InstanceNorm eps 1e-5 affine, LeakyReLU), He init (InitWeights_He(1e-2), as get_network_from_plans.py:40)
      then a seeded perturbation of every bias and norm parameter so a dropped bias or scale moves the output.
      nnunet_3d: patch 64^3 (REDUCED from a typical 128^3 plan), 1 channel in, 3 classes; nnunet_2d: patch 256^2,
      1 channel, 4 classes; totalseg_3d: TotalSegmentator's network configuration as its source gives it (its
      plans file is downloaded with the weights and is not in the source, so the 3d_fullres default plan of a
      1.5 mm isotropic CT is used: patch 128^3, 6 stages 32..320; 1 channel in; 25 outputs = background + the 24
      classes of part 291 class_map_part_organs, map_to_binary.py:874-901 and :1124; mirroring off: trainer
      nnUNetTrainerNoMirroring, map_tasks_config.py:41; tile step 0.5, nnunet.py:601; Gaussian, nnunet.py:310).
      For these three the unit also writes:
        - the TWIN: the same network as a Mojolearn Sequential layer plan (conv, instance norm, leaky relu,
          transposed conv, concat) with the PlainConvUNet's weights under the Sequential's names, checked HERE by
          running the plan in torch against the PlainConvUNet (twin_check_rel in the row); the Mojolearn half
          builds it, loads the weights and runs predict, sliding_window_inference and dtype='float16' on it
          (an imported ONNX program has neither a sliding window nor a float16 run);
        - SLIDING WINDOW: MONAI's sliding_window_inference (monai/inferers/utils.py:42) over a volume larger than
          the patch (sizes not multiples of the step, so the last window is clamped), Gaussian importance
          (sigma_scale 0.125), the predictor wrapped in nnU-Net's mirror test-time augmentation
          (nnunetv2/inference/predict_from_raw_data.py:574-590; axes (0,1,2) / (0,1); none for totalseg_3d, whose
          trainer has no mirroring). MONAI is imported from --site when it imports; otherwise a line-for-line port
          of the same function for this case (no padding, no buffering) is used, and the row says which. When
          MONAI imports, the port is run too and its difference to MONAI is recorded (swi_port_vs_monai_rel);
        - FLOAT16: torch.autocast(float16) as CUDA runs it (the family's autocast: predict_from_raw_data.py:681),
          emulated exactly by rules in float32 words: every convolution and transposed convolution takes its
          input, weight and bias rounded to float16, sums in float32 and rounds its output to float16 once;
          instance norm and leaky relu compute in float32 on float16 values and round their output once (CUDA's
          opmath); concat keeps float16. This is the comparison target (torch_out_fp16.npy). Where CPU autocast
          runs float16 for these ops (--cpu-autocast), its output is saved beside it
          (torch_out_fp16_cpu_autocast.npy, reference only: CPU float16 kernels may accumulate in float16).
          The sliding window in float16: the same windows predicted by the float16 rules, the blend in float32,
          the result rounded to float16 once (what Mojolearn's sliding_window_inference(dtype='float16') does).

Per model the unit writes into --out: <name>.onnx (opset 17, dynamo=False), <name>.input.npy (input 0) and
<name>.inputs.npz (every input by ONNX name), <name>.torch_out.npy (output 0) and <name>.torch_outs.npz (every
output by name), <name>.json (ops and attributes of the exported graph, shapes, seeds, torch version, tolerances,
times); nnU-Net family also <name>.twin.npz, <name>.torch_out_fp16.npy, <name>.swi_input.npy,
<name>.swi_torch_out.npy, <name>.swi_torch_out_fp16.npy. Then MODELS.json, the manifest of every unit, ok or
failed (a failed unit records its exception and traceback tail; the others go on).

PARALLEL PLAN: each model is an independent unit run in its own process (a crash, an out-of-memory kill or an
exception loses only that model). --jobs units at once, each with --threads torch threads; on Linux the default
jobs is min(units, cores // 4, available memory // 6 GiB, an estimate of one 3-D unit's peak, not measured) with
cores // jobs threads each; on macOS (this 16 GB laptop, where lane jobs hung the window server on 2026-11-27) the
default is ONE unit at a time with every core's threads. Inside a unit the work is torch's (intra-op threads); the
ONNX export itself is serial in torch's tracer.

No network access except the two libraries' own weight downloads named above. No pickled checkpoint is loaded.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
import types
import zlib
from argparse import Namespace

HERE = os.path.dirname(os.path.abspath(__file__))
EV = os.path.expanduser("~/mojolearn-evidence")
DEFAULT_OUT = os.path.join(EV, "imaging-e2e-20261129", "ref")
DEFAULT_MIRAI = os.path.join(EV, "onnx-coverage-20261129", "mirai-src")
DEFAULT_SYBIL = os.path.join(EV, "reference-sources", "sybil-src")
DEFAULT_SITE = os.path.join(EV, "reference-sources", "site")

# Tolerances, compared as max |ours - torch| / max |torch| over each output (run_mojolearn.py).
# float32: 1e-4 (the brief's), every model: the two sides sum the same products in different orders, so they
# agree to a few float32 ulps of the largest value per layer; deep networks (DenseNet's 120 convolutions) stay
# well inside 1e-4.
# float16: 1e-2: one float16 ulp is 2^-11 = 4.9e-4 of a value; a float32 sum that differs in its last bit rounds
# to a different float16 now and then, and the change travels through the following layers.
TOL_F32 = 1e-4
TOL_FP16 = 1e-2

MODELS = ["mirai_encoder", "mirai_aggregator_GlobalMaxPool", "mirai_aggregator_Simple_AttentionPool",
          "mirai_aggregator_GlobalAvgPool", "mirai_full", "sybil", "xrv_densenet121_all", "xrv_resnet50_all",
          "r3d_18", "nnunet_3d", "nnunet_2d", "totalseg_3d"]


def seed_of(name, salt):
    """A fixed 31-bit seed per (model, purpose): the same on every run and machine."""
    return zlib.crc32(("%s/%s" % (name, salt)).encode()) & 0x7FFFFFFF


# ------------------------------------------------------------------------------------------------ ONNX listing
def listing(path):
    import onnx
    g = onnx.load(path).graph
    ops = collections.Counter(n.op_type for n in g.node)
    attrs = collections.defaultdict(set)
    for n in g.node:
        for a in n.attribute:
            v = onnx.helper.get_attribute_value(a)
            if isinstance(v, bytes):
                v = v.decode(errors="replace")
            if hasattr(v, "dims"):
                v = "tensor"
            attrs[n.op_type].add((a.name, json.dumps(v, default=str)))

    def shape(vi):
        t = vi.type.tensor_type
        return [d.dim_value if d.HasField("dim_value") else (d.dim_param or "?") for d in t.shape.dim]

    inits = {i.name for i in g.initializer}
    return {"ops": dict(sorted(ops.items())), "attrs": {k: sorted(v)[:40] for k, v in sorted(attrs.items())},
            "inputs": [{"name": i.name, "shape": shape(i), "elem_type": i.type.tensor_type.elem_type}
                       for i in g.input if i.name not in inits],
            "outputs": [{"name": o.name, "shape": shape(o)} for o in g.output],
            "nodes": len(g.node), "initializers": len(g.initializer)}


# ------------------------------------------------------------------------------------------------ Mirai
# The construction of onnx-coverage-20261129/export_mirai.py (which exported these graphs once), with its shims.
RF_KEYS = ("density binary_family_history binary_biopsy_benign binary_biopsy_LCIS binary_biopsy_atypical_hyperplasia "
           "age menarche_age menopause_age first_pregnancy_age prior_hist race parous menopausal_status weight height "
           "ovarian_cancer ovarian_cancer_age ashkenazi brca mom_bc_cancer_history m_aunt_bc_cancer_history "
           "p_aunt_bc_cancer_history m_grandmother_bc_cancer_history p_grantmother_bc_cancer_history "
           "sister_bc_cancer_history mom_oc_cancer_history m_aunt_oc_cancer_history p_aunt_oc_cancer_history "
           "m_grandmother_oc_cancer_history p_grantmother_oc_cancer_history sister_oc_cancer_history hrt_type "
           "hrt_duration hrt_years_ago_stopped").split()


def mirai_modules(src):
    sys.path.insert(0, src)
    import onconet  # onconet/__init__.py only sets __version__
    # SHIM 1: skip onconet/models/__init__.py (it imports the datasets and their data dependencies)
    pkg = types.ModuleType("onconet.models")
    pkg.__path__ = [os.path.join(src, "onconet", "models")]
    sys.modules["onconet.models"] = pkg
    onconet.models = pkg
    import onconet.models.blocks  # noqa: F401  registers BasicBlock
    import onconet.models.pools  # noqa: F401  registers the pools
    import onconet.utils.risk_factors as rf_mod
    import onconet.models.mirai_full as mirai_full_mod
    from onconet.models.custom_resnet import CustomResnet
    from onconet.models.hiddens_transfomer import AllImageTransformer
    # SHIM 2: RiskFactorVectorizer reads patient metadata only through parse_risk_factors
    rf_mod.parse_risk_factors = lambda args: {}
    # SHIM 3: MiraiFull's load_model torch.load-s a snapshot; replaced by modules built from source
    prebuilt = {}
    mirai_full_mod.load_model = lambda path, args, do_wrap_model=True: prebuilt[path]
    return CustomResnet, AllImageTransformer, mirai_full_mod, prebuilt


def mirai_common_args():
    return dict(
        cuda=False, model_parallel=False, num_shards=1, num_classes=2, max_followup=5,
        survival_analysis_setup=True, make_probs_indep=False, use_risk_factors=True, deep_risk_factor_pool=False,
        pred_risk_factors=True, use_pred_risk_factors_at_test=True, use_pred_risk_factors_if_unk=False,
        replace_snapshot_pool=False, mask_prob=0.0, risk_factor_keys=list(RF_KEYS), metadata_path=None,
        risk_factor_metadata_path=None, predict_birads=False, use_region_annotation=False,
        region_annotation_loss_type="pred_region", use_spatial_transformer=False, use_precomputed_hiddens=False,
        wrap_model=False, model_name="mirai_full")


def mirai_encoder_args():
    a = mirai_common_args()
    a.update(pool_name="GlobalMaxPool", dropout=0.0, num_chan=3, block_layout=[[("BasicBlock", 2)]] * 4,
             block_widening_factor=1, num_groups=1, input_dim=512, pretrained_on_imagenet=False,
             pretrained_imagenet_model_name="resnet18")
    return Namespace(**a)


def mirai_transformer_args(pool_name):
    a = mirai_common_args()
    a.update(pool_name=pool_name, dropout=0.0, num_layers=1, transfomer_hidden_dim=512, num_heads=8, num_images=4,
             precomputed_hidden_dim=512, pred_both_sides=False, pred_missing_mammos=False,
             also_pred_given_mammos=False)
    return Namespace(**a)


def build_mirai(name, args, torch):
    CustomResnet, AllImageTransformer, mirai_full_mod, prebuilt = mirai_modules(args.mirai_src)
    H, W = 2048, 1664  # img_size [1664, 2048] is (width, height)
    nn = torch.nn
    seqs = (torch.zeros(1, 4, dtype=torch.long), torch.tensor([[0, 1, 0, 1]], dtype=torch.long),
            torch.tensor([[0, 0, 1, 1]], dtype=torch.long))
    seq_names = ["time_seq", "view_seq", "side_seq"]
    g = torch.Generator().manual_seed(seed_of(name, "input"))

    class EncoderOneView(nn.Module):
        def __init__(self, enc):
            super().__init__()
            self.enc = enc

        def forward(self, x):
            logit, hidden, _ = self.enc(x, None, None)
            return logit, hidden[:, : self.enc._model.args.img_only_dim]

    class Aggregator(nn.Module):
        def __init__(self, tr):
            super().__init__()
            self.tr = tr

        def forward(self, img_x, time_seq, view_seq, side_seq):
            logit, hidden, _ = self.tr(img_x, None, {"time_seq": time_seq, "view_seq": view_seq,
                                                     "side_seq": side_seq})
            return logit, hidden

    class Full(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x, time_seq, view_seq, side_seq):
            logit, hidden, _ = self.m(x, None, {"time_seq": time_seq, "view_seq": view_seq, "side_seq": side_seq})
            return logit, hidden

    if name == "mirai_encoder":
        m = EncoderOneView(CustomResnet(mirai_encoder_args()))
        return m, (torch.randn(1, 3, H, W, generator=g),), ["image"], ["encoder_logit", "image_hidden"], \
            "random init (no Mirai snapshot); real image size 2048 x 1664"
    if name.startswith("mirai_aggregator_"):
        pool = name[len("mirai_aggregator_"):]
        m = Aggregator(AllImageTransformer(mirai_transformer_args(pool)))
        return m, (torch.randn(1, 4, 512, generator=g),) + seqs, ["view_hiddens"] + seq_names, \
            ["logit", "transformer_hidden"], "random init; the released transformer's pool is one of three, each exported"
    prebuilt["encoder"] = CustomResnet(mirai_encoder_args())
    prebuilt["transformer"] = AllImageTransformer(mirai_transformer_args("GlobalMaxPool"))
    top = Namespace(img_encoder_snapshot="encoder", transformer_snapshot="transformer", freeze_image_encoder=False)
    m = Full(mirai_full_mod.MiraiFull(top))
    return m, (torch.randn(1, 3, 4, H, W, generator=g),) + seqs, ["images"] + seq_names, \
        ["logit", "transformer_hidden"], "random init; 4 views at the real 2048 x 1664"


# ------------------------------------------------------------------------------------------------ Sybil
def build_sybil(name, args, torch):
    src = args.sybil_src
    sys.path.insert(0, src)
    # sybil/__init__.py imports sybil.model (the DICOM pipeline and its dependencies); the network needs none of it.
    pkg = types.ModuleType("sybil")
    pkg.__path__ = [os.path.join(src, "sybil")]
    sys.modules["sybil"] = pkg
    import torchvision
    import sybil.models.sybil as sybil_mod  # imports torchvision, the pool, the hazard layer, the risk vectorizer
    orig = torchvision.models.video.r3d_18
    # sybil.py:15 calls r3d_18(pretrained=True) (a download); the same architecture with random init instead
    torchvision.models.video.r3d_18 = lambda *a, **k: orig(weights=None)
    try:
        # parsing.py:228 max_followup 6, :334-337 dropout 0.25 (no effect in eval)
        net = sybil_mod.SybilNet(Namespace(dropout=0.25, max_followup=6))
    finally:
        torchvision.models.video.r3d_18 = orig
    nn = torch.nn

    class SybilOut(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            out = self.net(x)
            return out["logit"], out["hidden"]

    shape = (1, 3, 200, 256, 256) if args.full_shapes else (1, 3, 64, 128, 128)
    g = torch.Generator().manual_seed(seed_of(name, "input"))
    note = ("random init (no Sybil checkpoint, r3d_18 weights=None); input %s%s" %
            (shape, "" if args.full_shapes else ", REDUCED from (1, 3, 200, 256, 256) for the host column's memory"))
    return SybilOut(net), (torch.randn(*shape, generator=g),), ["volume"], ["logit", "hidden"], note


# ------------------------------------------------------------------------------------------------ torchxrayvision
def build_xrv(name, args, torch):
    import torchxrayvision as xrv
    if name == "xrv_densenet121_all":
        m, shape = xrv.models.DenseNet(weights="densenet121-res224-all"), (1, 1, 224, 224)
    else:
        m, shape = xrv.models.ResNet(weights="resnet50-res512-all"), (1, 1, 512, 512)
    g = torch.Generator().manual_seed(seed_of(name, "input"))
    x = torch.rand(*shape, generator=g) * 2048.0 - 1024.0  # xrv's input range [-1024, 1024]
    return m, (x,), ["image"], ["pathologies"], "REAL weights (torchxrayvision's own download); input %s" % (shape,)


# ------------------------------------------------------------------------------------------------ torchvision r3d_18
def build_r3d(name, args, torch):
    import torchvision
    W = torchvision.models.video.R3D_18_Weights
    try:
        m = torchvision.models.video.r3d_18(weights=W.KINETICS400_V1)
        note = "REAL KINETICS400_V1 weights (torchvision's own download)"
    except Exception as e:  # a failed download: the same architecture, seeded random init, stated
        m = torchvision.models.video.r3d_18(weights=None)
        note = "random init: the KINETICS400_V1 download failed (%s: %s)" % (type(e).__name__, str(e)[:200])
    g = torch.Generator().manual_seed(seed_of(name, "input"))
    return m, (torch.randn(1, 3, 16, 112, 112, generator=g),), ["clip"], ["logits"], note + "; input (1, 3, 16, 112, 112)"


# ------------------------------------------------------------------------------------------------ nnU-Net family
NNUNET = {
    # name: (spatial dims, patch, in channels, classes, mirror axes, sliding-window volume, sw_batch_size, overlap)
    "nnunet_3d": (3, (64, 64, 64), 1, 3, (0, 1, 2), (96, 80, 112), 2, 0.5),
    "nnunet_2d": (2, (256, 256), 1, 4, (0, 1), (400, 336), 4, 0.5),
    "totalseg_3d": (3, (128, 128, 128), 1, 25, None, (160, 144, 176), 1, 0.5),
}


def nnunet_topology(patch, min_edge=4):
    """network_topology.py:30-100 get_pool_and_conv_props for equal spacing on every axis: pool every axis whose
    size is at least 2 * min_edge (one axis left: at least 3 * min_edge), halving it (ceil), until none can;
    3 x 3 (x 3) kernels at every stage. Returns (strides per stage, kernels per stage)."""
    dim = len(patch)
    size = list(patch)
    strides = [[1] * dim]
    while True:
        valid = [i for i in range(dim) if size[i] >= 2 * min_edge]
        if len(valid) < 1:
            break
        if len(valid) == 1 and size[valid[0]] < 3 * min_edge:
            break
        for v in valid:
            size[v] = int(math.ceil(size[v] / 2))
        strides.append([2 if i in valid else 1 for i in range(dim)])
    return strides, [[3] * dim for _ in strides]


def nnunet_site(args):
    if args.site not in sys.path:
        sys.path.append(args.site)  # last: the venv's torch and numpy win over anything in the site dir


def build_nnunet(name, args, torch):
    nnunet_site(args)
    from dynamic_network_architectures.architectures.unet import PlainConvUNet
    from dynamic_network_architectures.initialization.weight_init import InitWeights_He
    nn = torch.nn
    dims, patch, cin, classes = NNUNET[name][:4]
    strides, kernels = nnunet_topology(patch)
    n = len(strides)
    maxf = 320 if dims == 3 else 512  # default_experiment_planner.py:64-65
    features = [min(maxf, 32 * 2 ** i) for i in range(n)]  # :234-235
    conv_op = nn.Conv3d if dims == 3 else nn.Conv2d
    norm_op = nn.InstanceNorm3d if dims == 3 else nn.InstanceNorm2d
    arch = dict(input_channels=cin, n_stages=n, features_per_stage=features, conv_op=conv_op, kernel_sizes=kernels,
                strides=strides, n_conv_per_stage=[2] * n, num_classes=classes, n_conv_per_stage_decoder=[2] * (n - 1),
                conv_bias=True, norm_op=norm_op, norm_op_kwargs={"eps": 1e-5, "affine": True}, dropout_op=None,
                dropout_op_kwargs=None, nonlin=nn.LeakyReLU, nonlin_kwargs={"inplace": True},
                deep_supervision=False)
    torch.manual_seed(seed_of(name, "weights"))
    net = PlainConvUNet(**arch)
    net.apply(InitWeights_He(1e-2))
    # seeded perturbation of the parameters He init leaves constant (conv biases 0, norm scale 1 / shift 0)
    gp = torch.Generator().manual_seed(seed_of(name, "perturb"))
    with torch.no_grad():
        for mod in net.modules():
            if isinstance(mod, (nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d, nn.ConvTranspose3d)) and mod.bias is not None:
                mod.bias.add_(0.05 * torch.randn(mod.bias.shape, generator=gp))
            if isinstance(mod, norm_op) and mod.weight is not None:
                mod.weight.add_(0.1 * torch.randn(mod.weight.shape, generator=gp))
                mod.bias.add_(0.1 * torch.randn(mod.bias.shape, generator=gp))
    g = torch.Generator().manual_seed(seed_of(name, "input"))
    x = torch.randn(1, cin, *patch, generator=g)
    desc = {k: (v.__name__ if isinstance(v, type) else v) for k, v in arch.items()}
    note = ("PlainConvUNet as nnU-Net v2's default planner configures it; He init + seeded bias/norm perturbation; "
            "patch %s" % (patch,))
    return net, (x,), ["patch"], ["logits"], note, desc


def twin_plan(net, dims, torch):
    """The PlainConvUNet as a Mojolearn Sequential layer plan [[method, [args]], ...] and its weights under the
    Sequential's names ("<layer index>.weight" / ".bias", load_state_dict's torch layout). Walks the modules as
    PlainConvEncoder.forward and UNetDecoder.forward (unet_decoder.py:100-119) run them."""
    nn = torch.nn
    layers, state = [], {}
    conv_t = nn.ConvTranspose3d if dims == 3 else nn.ConvTranspose2d
    conv = nn.Conv3d if dims == 3 else nn.Conv2d
    inorm = nn.InstanceNorm3d if dims == 3 else nn.InstanceNorm2d

    def one(v, what):
        v = list(v) if isinstance(v, (tuple, list)) else [v]
        if len(set(v)) != 1:
            raise ValueError("the twin plan takes the same %s on every axis, got %s" % (what, v))
        return int(v[0])

    def add(kind, a, params):
        idx = len(layers)
        layers.append([kind, a])
        for k, t in params.items():
            if t is not None:
                state["%d.%s" % (idx, k)] = t.detach().to(torch.float32).contiguous().numpy().copy()
        return idx

    def add_conv(c):
        k, s, p = one(c.kernel_size, "kernel"), one(c.stride, "stride"), one(c.padding, "padding")
        if one(c.dilation, "dilation") != 1 or c.groups != 1:
            raise ValueError("the twin plan takes dilation 1 and groups 1")
        bias = c.bias is not None
        if dims == 3:  # Sequential.conv3d(out_channels, kernel_size, stride, padding, dilation, groups, bias)
            return add("conv3d", [c.out_channels, k, s, p, 1, 1, bias], {"weight": c.weight, "bias": c.bias})
        # Sequential.conv2d(out_channels, kernel_size, stride, padding, bias, groups)
        return add("conv2d", [c.out_channels, k, s, p, bias, 1], {"weight": c.weight, "bias": c.bias})

    def block(cb):  # ConvDropoutNormReLU: all_modules in order (simple_conv_blocks.py:42-68)
        last = None
        for m in cb.all_modules:
            if isinstance(m, conv):
                last = add_conv(m)
            elif isinstance(m, inorm):
                if not m.affine or m.track_running_stats:
                    raise ValueError("the twin plan takes affine instance norm without running statistics")
                # Sequential.instance_norm{3,2}d(num_features, eps, momentum, affine, track_running_stats)
                last = add("instance_norm%dd" % dims, [m.num_features, float(m.eps), 0.1, True, False],
                           {"weight": m.weight, "bias": m.bias})
            elif isinstance(m, nn.LeakyReLU):
                last = add("leaky_relu", [float(m.negative_slope)], {})
            else:
                raise ValueError("the twin plan has no layer for %s" % type(m).__name__)
        return last

    skips = []
    for stage in net.encoder.stages:  # plain_conv_encoder.py:83-87
        last = None
        for sub in stage:
            for cb in sub.convs:
                last = block(cb)
        skips.append(last)
    for s in range(len(net.decoder.stages)):
        tc = net.decoder.transpconvs[s]
        if not isinstance(tc, conv_t):
            raise ValueError("decoder upsampling is %s" % type(tc).__name__)
        k, st = one(tc.kernel_size, "kernel"), one(tc.stride, "stride")
        # Sequential.conv_transpose{3,2}d(out_channels, kernel_size, stride, padding, output_padding, groups, bias,
        # dilation); its input is the previous layer: the bottleneck, then the previous decoder stage
        up = add("conv_transpose%dd" % dims, [tc.out_channels, k, st, one(tc.padding, "padding"),
                                             one(tc.output_padding, "output_padding"), 1, tc.bias is not None, 1],
                 {"weight": tc.weight, "bias": tc.bias})
        add("concat", [[up, skips[-(s + 2)]], 0], {})  # torch.cat((x, skip), 1): upsampled first
        for cb in net.decoder.stages[s].convs:
            block(cb)
    add_conv(net.decoder.seg_layers[-1])
    return layers, state


def h16(t):
    """A float32 tensor rounded to float16 values (round to nearest even), kept in float32 words."""
    return t.half().float()


def run_plan(layers, state, x, torch, half=False):
    """Run a twin plan in torch from its weights (float32; with half=True the float16 autocast rules of the module
    docstring)."""
    F = torch.nn.functional
    outs = []
    h = h16(x) if half else x

    def W(i, k):
        t = state.get("%d.%s" % (i, k))
        if t is None:
            return None
        t = torch.from_numpy(t)
        return h16(t) if half else t

    for i, (kind, a) in enumerate(layers):
        if kind in ("conv3d", "conv2d"):
            fn = F.conv3d if kind == "conv3d" else F.conv2d
            stride, pad = a[2], a[3]
            h = fn(h, W(i, "weight"), W(i, "bias"), stride=stride, padding=pad)
            h = h16(h) if half else h
        elif kind.startswith("conv_transpose"):
            fn = F.conv_transpose3d if kind.endswith("3d") else F.conv_transpose2d
            h = fn(h, W(i, "weight"), W(i, "bias"), stride=a[2], padding=a[3], output_padding=a[4], groups=a[5],
                   dilation=a[7])
            h = h16(h) if half else h
        elif kind.startswith("instance_norm"):
            # statistics and parameters float32 in both forms; the output rounded once under the half rules
            w = torch.from_numpy(state["%d.weight" % i])
            b = torch.from_numpy(state["%d.bias" % i])
            h = F.instance_norm(h, weight=w, bias=b, use_input_stats=True, eps=a[1])
            h = h16(h) if half else h
        elif kind == "leaky_relu":
            h = F.leaky_relu(h, a[0])
            h = h16(h) if half else h
        elif kind == "concat":
            h = torch.cat([outs[j] if j >= 0 else x for j in a[0]], dim=1 + a[1])
        else:
            raise ValueError("run_plan: no rule for " + kind)
        outs.append(h)
    return h


def mirror_predictor(fn, axes, torch):
    """nnU-Net's _internal_maybe_mirror_and_predict (predict_from_raw_data.py:574-590) around fn."""
    import itertools
    if not axes:
        return fn
    ax = [m + 2 for m in axes]
    combos = [c for i in range(len(ax)) for c in itertools.combinations(ax, i + 1)]

    def pred(x):
        p = fn(x)
        for c in combos:
            p = p + torch.flip(fn(torch.flip(x, c)), c)
        return p / (len(combos) + 1)
    return pred


def swi_port(x, roi, sw_batch_size, predictor, overlap, sigma_scale, torch):
    """monai/inferers/utils.py:42-357 sliding_window_inference for this harness's case, line for line: every axis
    of the volume at least the window (no padding), no buffering, roi_weight_map None, mode 'gaussian', outputs of
    the window's size. Window starts: data/utils.py:163-203 dense_patch_slices with _get_scan_interval
    (utils.py:399-421); importance: data/utils.py:1102-1123 compute_importance_map."""
    nd = len(roi)
    image = list(x.shape[2:])
    interval = []
    for i in range(nd):
        if roi[i] == image[i]:
            interval.append(int(roi[i]))
        else:
            v = int(roi[i] * (1 - overlap))
            interval.append(v if v > 0 else 1)
    starts = []
    for d in range(nd):
        if interval[d] == 0:
            num = 1
        else:
            n = int(math.ceil(float(image[d]) / interval[d]))
            first = next((k for k in range(n) if k * interval[d] + roi[d] >= image[d]), None)
            num = first + 1 if first is not None else 1
        starts.append([k * interval[d] - max(k * interval[d] + roi[d] - image[d], 0) for k in range(num)])
    import itertools
    import numpy as np
    grid = np.asarray([g.flatten() for g in np.meshgrid(*starts, indexing="ij")]).T
    slices = [tuple(slice(int(s), int(s) + roi[d]) for d, s in enumerate(row)) for row in grid]
    imp = None
    for i in range(nd):
        t = torch.arange(start=-(roi[i] - 1) / 2.0, end=(roi[i] - 1) / 2.0 + 1, dtype=torch.float)
        t = torch.exp(t ** 2 / (-2 * (roi[i] * sigma_scale) ** 2))
        imp = imp.unsqueeze(-1) * t[(None,) * i] if i > 0 else t
    imp = torch.clamp_(imp.to(torch.float), min=max(torch.min(imp).item(), 1e-3))[None, None]
    B = x.shape[0]
    out = cnt = None
    total = len(slices) * B
    for g0 in range(0, total, sw_batch_size):
        idxs = list(range(g0, min(g0 + sw_batch_size, total)))
        win = torch.cat([x[(slice(i // len(slices), i // len(slices) + 1), slice(None)) + slices[i % len(slices)]]
                         for i in idxs])
        p = predictor(win)
        if out is None:
            out = torch.zeros([B, p.shape[1]] + image, dtype=torch.float32)
            cnt = torch.zeros([1, 1] + image, dtype=torch.float32)
            for s in slices:
                cnt[(slice(None), slice(None)) + s] += imp
        p = p * imp
        for j, i in enumerate(idxs):
            out[(slice(i // len(slices), i // len(slices) + 1), slice(None)) + slices[i % len(slices)]] += p[j:j + 1]
    return out / cnt, len(slices)


def nnunet_extras(name, net, x, ref, args, torch, row, save):
    """The twin plan, the sliding-window references and the float16 references of an nnU-Net-family unit (`ref`
    is the PlainConvUNet's float32 output on `x`)."""
    import numpy as np
    dims, patch, cin, classes, mirror, volume, sw_batch, overlap = NNUNET[name]
    layers, state = twin_plan(net, dims, torch)
    with torch.no_grad():
        tw = run_plan(layers, state, x, torch)
    rel = float((tw - ref).abs().max() / ref.abs().max().clamp_min(1e-30))
    np.savez(os.path.join(args.out, name + ".twin.npz"), **state)
    row["twin"] = {"input_shape": [cin] + list(patch), "layers": layers, "weights": name + ".twin.npz",
                   "classes": classes, "twin_check_rel": rel,
                   "note": "the PlainConvUNet as a Sequential: conv, instance norm, leaky relu, transposed conv, "
                           "concat [upsampled, skip]; twin_check_rel is the torch run of this plan against the "
                           "PlainConvUNet (it must be at float32 rounding level)"}
    if not rel < 1e-5:
        raise RuntimeError("twin plan does not reproduce the PlainConvUNet in torch (rel %.3g)" % rel)
    # float16 (autocast as CUDA runs it, emulated)
    with torch.no_grad():
        f16 = run_plan(layers, state, x, torch, half=True)
    save(name + ".torch_out_fp16.npy", f16)
    row["fp16"] = {"reference": name + ".torch_out_fp16.npy", "tol_rel": TOL_FP16,
                   "rules": "CUDA autocast float16, emulated in float32 words (module docstring)",
                   "vs_float32_rel": float((f16 - ref).abs().max() / ref.abs().max())}
    voxels = int(np.prod(patch))
    if args.cpu_autocast == "all" or (args.cpu_autocast == "small" and voxels <= 64 ** 3):
        try:
            t0 = time.time()
            with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.float16):
                ca = net(x)
            ca = ca.to(torch.float32)
            save(name + ".torch_out_fp16_cpu_autocast.npy", ca)
            row["fp16"]["cpu_autocast"] = {"file": name + ".torch_out_fp16_cpu_autocast.npy",
                                           "vs_emulated_rel": float((ca - f16).abs().max() / f16.abs().max()),
                                           "seconds": round(time.time() - t0, 2)}
        except Exception as e:
            row["fp16"]["cpu_autocast"] = {"error": "%s: %s" % (type(e).__name__, str(e)[:300])}
    else:
        row["fp16"]["cpu_autocast"] = {"skipped": "--cpu-autocast %s, patch of %d voxels" % (args.cpu_autocast, voxels)}
    # sliding window over a larger volume
    g = torch.Generator().manual_seed(seed_of(name, "volume"))
    vol = torch.randn(1, cin, *volume, generator=g)
    save(name + ".swi_input.npy", vol)
    monai_fn, monai_err = None, None
    try:
        nnunet_site(args)
        from monai.inferers import sliding_window_inference as monai_fn
        import monai
        monai_ver = getattr(monai, "__version__", "?")
    except Exception as e:
        monai_err = "%s: %s" % (type(e).__name__, str(e)[:300])
    pred32 = mirror_predictor(lambda w: net(w), mirror, torch)
    pred16 = mirror_predictor(lambda w: run_plan(layers, state, w, torch, half=True), mirror, torch)
    cfg = {"roi_size": list(patch), "sw_batch_size": sw_batch, "overlap": overlap, "mode": "gaussian",
           "sigma_scale": 0.125, "padding_mode": "constant", "cval": 0.0,
           "mirror_axes": list(mirror) if mirror else None, "volume": [1, cin] + list(volume),
           "input": name + ".swi_input.npy", "reference": name + ".swi_torch_out.npy",
           "reference_fp16": name + ".swi_torch_out_fp16.npy", "tol_rel": TOL_F32, "tol_rel_fp16": TOL_FP16}
    t0 = time.time()
    with torch.no_grad():
        port, nwin = swi_port(vol, list(patch), sw_batch, pred32, overlap, 0.125, torch)
        if monai_fn is not None:
            ref_swi = monai_fn(vol, list(patch), sw_batch, pred32, overlap=overlap, mode="gaussian",
                               sigma_scale=0.125, padding_mode="constant", cval=0.0)
            ref_swi = ref_swi.as_tensor() if hasattr(ref_swi, "as_tensor") else ref_swi
            cfg["implementation"] = "monai %s" % monai_ver
            cfg["swi_port_vs_monai_rel"] = float((port - ref_swi).abs().max() / ref_swi.abs().max())
        else:
            ref_swi = port
            cfg["implementation"] = "port of monai/inferers/utils.py (MONAI did not import: %s)" % monai_err
        cfg["windows"] = nwin
        save(name + ".swi_torch_out.npy", ref_swi)
        if monai_fn is not None:
            p16 = monai_fn(vol, list(patch), sw_batch, pred16, overlap=overlap, mode="gaussian", sigma_scale=0.125,
                           padding_mode="constant", cval=0.0)
            p16 = p16.as_tensor() if hasattr(p16, "as_tensor") else p16
        else:
            p16, _ = swi_port(vol, list(patch), sw_batch, pred16, overlap, 0.125, torch)
        save(name + ".swi_torch_out_fp16.npy", h16(p16))
    cfg["seconds"] = round(time.time() - t0, 2)
    row["sliding_window"] = cfg


# ------------------------------------------------------------------------------------------------ one unit
def run_unit(name, args):
    import numpy as np
    import torch
    torch.set_num_threads(max(1, args.threads))
    torch.manual_seed(seed_of(name, "weights"))
    row = {"name": name, "status": "running", "torch": torch.__version__, "threads": torch.get_num_threads(),
           "tol_rel": TOL_F32, "seeds": {"weights": seed_of(name, "weights"), "input": seed_of(name, "input")}}
    try:
        import torchvision
        row["torchvision"] = torchvision.__version__
    except Exception:
        pass
    t0 = time.time()

    def save(fname, t):
        np.save(os.path.join(args.out, fname), t.detach().to(torch.float32).contiguous().numpy()
                if hasattr(t, "detach") else t)

    try:
        desc = None
        if name.startswith("mirai"):
            m, inputs, in_names, out_names, note = build_mirai(name, args, torch)
            row["family"] = "mirai"
        elif name == "sybil":
            m, inputs, in_names, out_names, note = build_sybil(name, args, torch)
            row["family"] = "sybil"
        elif name.startswith("xrv"):
            m, inputs, in_names, out_names, note = build_xrv(name, args, torch)
            row["family"] = "torchxrayvision"
        elif name == "r3d_18":
            m, inputs, in_names, out_names, note = build_r3d(name, args, torch)
            row["family"] = "torchvision"
        elif name in NNUNET:
            m, inputs, in_names, out_names, note, desc = build_nnunet(name, args, torch)
            row["family"] = "nnunet"
            row["architecture"] = desc
        else:
            raise ValueError("unknown model " + name)
        row["weights_note"] = note
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        t1 = time.time()
        with torch.no_grad():
            outs = m(*inputs)
        outs = outs if isinstance(outs, (tuple, list)) else (outs,)
        row["torch_seconds"] = round(time.time() - t1, 2)
        path = os.path.join(args.out, name + ".onnx")
        t1 = time.time()
        with torch.no_grad():
            torch.onnx.export(m, tuple(inputs), path, opset_version=17, dynamo=False, input_names=in_names,
                              output_names=out_names)
        row["export_seconds"] = round(time.time() - t1, 2)
        row["onnx"] = name + ".onnx"
        row["graph"] = listing(path)
        live = [i["name"] for i in row["graph"]["inputs"]]
        arrays = {}
        for n, t in zip(in_names, inputs):
            a = t.detach().contiguous().numpy()
            arrays[n] = a if a.dtype != np.float64 else a.astype(np.float32)
        np.savez(os.path.join(args.out, name + ".inputs.npz"), **arrays)
        np.save(os.path.join(args.out, name + ".input.npy"), arrays[in_names[0]])
        row["inputs"] = [{"name": n, "shape": list(arrays[n].shape), "dtype": str(arrays[n].dtype),
                          "in_graph": n in live} for n in in_names]
        outd = {n: o.detach().to(torch.float32).contiguous().numpy() for n, o in zip(out_names, outs)}
        np.savez(os.path.join(args.out, name + ".torch_outs.npz"), **outd)
        np.save(os.path.join(args.out, name + ".torch_out.npy"), outd[out_names[0]])
        row["outputs"] = [{"name": n, "shape": list(outd[n].shape),
                           "max_abs": float(np.abs(outd[n]).max()) if outd[n].size else 0.0} for n in out_names]
        if name in NNUNET:
            nnunet_extras(name, m, inputs[0], outs[0], args, torch, row, save)
        row["status"] = "ok"
    except Exception as e:
        row["status"] = "failed"
        row["error"] = "%s: %s" % (type(e).__name__, str(e)[:800])
        row["traceback_tail"] = traceback.format_exc().splitlines()[-14:]
    row["seconds"] = round(time.time() - t0, 2)
    with open(os.path.join(args.out, name + ".json"), "w") as f:
        json.dump(row, f, indent=1, default=str)
    print("REF %s %s %.1fs %s" % (name, row["status"], row["seconds"], row.get("error", "")), flush=True)
    return 0 if row["status"] == "ok" else 1


# ------------------------------------------------------------------------------------------------ driver
def mem_bytes():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 0


def plan_jobs(args, units):
    cores = os.cpu_count() or 1
    if args.jobs:
        jobs = args.jobs
    elif platform.system() == "Darwin":
        jobs = 1  # the laptop: one unit at a time (module docstring)
    else:
        jobs = max(1, min(len(units), cores // 4, mem_bytes() // (6 << 30) or 1))
    threads = args.threads or max(1, cores // jobs)
    return jobs, threads


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--models", default="", help="comma list (default: every model)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--mirai-src", default=DEFAULT_MIRAI)
    ap.add_argument("--sybil-src", default=DEFAULT_SYBIL)
    ap.add_argument("--site", default=DEFAULT_SITE, help="dir holding dynamic_network_architectures and monai")
    ap.add_argument("--full-shapes", action="store_true", help="Sybil at its real (1, 3, 200, 256, 256)")
    ap.add_argument("--cpu-autocast", choices=("none", "small", "all"), default="small",
                    help="also run torch CPU float16 autocast (small: patches up to 64^3 voxels)")
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=7200, help="seconds per unit")
    ap.add_argument("--one", default="", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    args.out = os.path.abspath(os.path.expanduser(args.out))
    if args.list:
        print("\n".join(MODELS))
        return 0
    os.makedirs(args.out, exist_ok=True)
    if args.one:
        return run_unit(args.one, args)
    units = [m for m in (args.models.split(",") if args.models else MODELS) if m]
    bad = [m for m in units if m not in MODELS]
    if bad:
        ap.error("unknown model(s) %s; --list prints them" % ",".join(bad))
    jobs, threads = plan_jobs(args, units)
    print("REF parallel plan: %d unit(s), %d at once, %d torch thread(s) each, %d core(s)" %
          (len(units), jobs, threads, os.cpu_count() or 1), flush=True)
    passthrough = ["--out", args.out, "--mirai-src", args.mirai_src, "--sybil-src", args.sybil_src,
                   "--site", args.site, "--cpu-autocast", args.cpu_autocast, "--threads", str(threads)]
    if args.full_shapes:
        passthrough.append("--full-shapes")
    pending, running, rc = list(units), {}, {}
    logs = os.path.join(args.out, "logs")
    os.makedirs(logs, exist_ok=True)
    t0 = time.time()
    while pending or running:
        while pending and len(running) < jobs:
            u = pending.pop(0)
            lf = open(os.path.join(logs, u + ".log"), "w")
            p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--one", u] + passthrough,
                                 stdout=lf, stderr=subprocess.STDOUT)
            running[u] = (p, lf, time.time())
        time.sleep(0.5)
        for u in list(running):
            p, lf, st = running[u]
            if p.poll() is None and time.time() - st > args.timeout:
                p.kill()
            if p.poll() is not None:
                lf.close()
                rc[u] = p.returncode
                del running[u]
                print("REF unit %s rc=%d %.0fs" % (u, p.returncode, time.time() - st), flush=True)
    manifest = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "host": platform.node(),
                "platform": platform.platform(), "python": sys.version.split()[0],
                "parallel_plan": {"units": len(units), "jobs": jobs, "threads": threads,
                                  "cores": os.cpu_count() or 1},
                "tolerances": {"float32_rel": TOL_F32, "float16_rel": TOL_FP16,
                               "measure": "max |ours - torch| / max |torch| over each output"},
                "seconds": round(time.time() - t0, 1), "models": []}
    try:
        import torch
        manifest["torch"] = torch.__version__
    except Exception:
        pass
    for u in units:
        jp = os.path.join(args.out, u + ".json")
        if os.path.isfile(jp):
            with open(jp) as f:
                row = json.load(f)
            if row.get("status") == "running":
                row["status"] = "failed"
                row["error"] = "the unit process ended (rc=%s) before it finished; see logs/%s.log" % (rc.get(u), u)
        else:
            row = {"name": u, "status": "failed",
                   "error": "no row written (rc=%s); see logs/%s.log" % (rc.get(u), u)}
        manifest["models"].append(row)
    with open(os.path.join(args.out, "MODELS.json"), "w") as f:
        json.dump(manifest, f, indent=1, default=str)
    ok = sum(1 for r in manifest["models"] if r.get("status") == "ok")
    print("REF done %d of %d ok; manifest %s" % (ok, len(units), os.path.join(args.out, "MODELS.json")), flush=True)
    for r in manifest["models"]:
        if r.get("status") != "ok":
            print("REF FAILED %s: %s" % (r["name"], str(r.get("error", ""))[:300]), flush=True)
    return 0 if ok == len(units) else 1


if __name__ == "__main__":
    sys.exit(main())
