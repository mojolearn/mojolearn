"""The three verification profiles of `python -m mojolearn verify`.

`--classic`: every lane outside the neural training set (classical training and inference, the routine tape
steps below, loaded-weight neural inference) plus the bundled saved models. `--neural`: the neural training,
backward and optimizer lanes. `--all`: both, in one sweep and one report. With no profile flag, verify runs
the classic profile on the base fixture.
"""

#: The profile names, as `--classic`, `--neural` and `--all` select them and the report names them.
PROFILES = ('classic', 'neural', 'all')

NEURAL_FAMILIES = frozenset(('byte_lm', 'neural', 'training', 'mamba',
                             'transformer', 'embedding', 'x_cnn'))
CLASSICAL_SEQUENCE = frozenset(('sequence-autoarima', 'sequence-stl', 'sequence-var',
                                'sequence-theta', 'sequence-croston', 'sequence-ets',
                                'sequence-garch', 'sequence-prophet'))
# One seeded forward, backward and optimizer step through the autograd tape
# (tools/identity_lanes/sequence.py): 64 rows, seconds, so routine `verify`
# covers the tape while full neural training stays opt-in.
ROUTINE_TAPE = frozenset(('sequence-tape-sequential', 'sequence-tape-program',
                          # lane seq-blocks-3: the sequence-block baselines, one seeded step on 32 sequences
                          'sequence-blocks-cnn1d', 'sequence-blocks-resnet1d', 'sequence-blocks-inceptiontime',
                          'sequence-blocks-gru-lengths', 'sequence-blocks-lstm-lengths',

                          # lane neural-blocks-3: composed models, one seeded step each
                          'sequence-composed-transformer', 'sequence-composed-mamba1',
                          'sequence-composed-mamba2', 'sequence-composed-mamba3',
                          'sequence-composed-recurrent',
                          'sequence-composed-conv1d',
                          # lane nn-losses: one seeded step per added loss
                          'sequence-composed-losses', 'sequence-composed-losses-3',  # lane p090n-optim: losses-3
                          'sequence-composed-losses-4',  # lane p090n-loss2: ignore_index, multi_margin
                          # lane nn-losses-2: log_softmax with nll / kl_div, and ctc
                          'sequence-composed-log-softmax-ctc',
                          # nn-recurrent: the recurrent options (tools/identity_lanes/nn_recurrent.py)
                          'sequence-blocks-bigru-lengths', 'sequence-blocks-bilstm',
                          'sequence-projected-lstm','sequence-blocks-projected-lstm',

                          # nn-attention begin: classic attention models, one seeded step each
                          'sequence-attention-encoder', 'sequence-attention-cross',
                          # nn-attention end
                          # nn-conv begin: the convolution and shape layers, one seeded step each
                          'sequence-nnconv-transpose', 'sequence-nnconv-pools', 'sequence-nnconv-pads',
                          'sequence-nnconv-upsample', 'sequence-nnconv-shuffle',
                          # nn-conv end
                          # nn-activations begin
                          'sequence-composed-activations',
                          'sequence-composed-activations-2',  # nn-extra: relu6 .. glu, one seeded step
                          # p090n-step: the public training step, one seeded step each
                          'sequence-composed-train-step', 'sequence-composed-train-step-ce',
                          'sequence-composed-train-steps',  # p090n-resident: three batches in one call
                          # p090n-blocks: the block kinds and the tied head, one seeded step each
                          'sequence-composed-blocks', 'sequence-composed-mamba1-block',
                          'sequence-composed-mamba2-block',
                          'sequence-composed-moe',  # p090n-kinds2: the moe layer, one seeded step
                          'sequence-composed-graph', 'sequence-composed-spectral',  # nf-leftovers-2: one seeded step each
                          'sequence-composed-state',  # cov-neural: fitted-state members, digests, next_tokens
                          'sequence-composed-cov-act', 'sequence-composed-pads2d-grad',  # cov-neural: one seeded step each
                          # p090n-bytelm: the language model recipe, one seeded step, evaluate, next_tokens
                          'sequence-language-model',
                          # nn-activations end
                          # nn-norms begin: group and instance norm models, one seeded step each
                          'sequence-norms-resnet1d-gn', 'sequence-norms-instance',
                          # nn-norms end
                          # lane nn-optim begin: Sequential.compile's optimizers and schedules, small fits
                          'sequence-optim-rmsprop', 'sequence-optim-adagrad', 'sequence-optim-lamb',
                          'sequence-optim-nadam-radam', 'sequence-optim-adamax-adadelta',  # lane p090n-optim
                          # lane nn-optim end
                          # nn-conv3d begin
                          'sequence-composed-conv3d', 'sequence-composed-pool3d',
                          # nn-conv3d end
                          # nn-unet-2: UNet under dice and dice_ce, one seeded step per model
                          'sequence-composed-unet',
                          # fp16-infer-1: fp16 autocast inference, one seeded step then the float16 predictions per model
                          'sequence-autocast-unet', 'sequence-autocast-dense', 'sequence-autocast-conv1d',
                          'sequence-autocast-conv3d', 'sequence-autocast-sliding-window',  # fp16-infer-2
                          'sequence-resident-weights',  # fp16-storage-1: the kept float32 / float16 weights
                          # nn-layers-3d: the 3-D decoder layers, the layer objects and the 3-D UNet
                          'sequence-composed-conv-transpose3d', 'sequence-composed-upsample3d',
                          'sequence-composed-layer-objects', 'sequence-composed-unet3d',
                          # nn-3d-infer: 3-D norms and flip, one seeded step; sliding-window inference
                          'sequence-composed-3d-flip', 'sequence-sliding-window',
                          'sequence-composed-afno2d',  # fft-3: AFNO2D as a Sequential layer, one seeded step
                          # nn-blocks-scatter begin: ops.Session scatter_add and segment reductions, one seeded backward
                          'ops-scatter-segment',
                          # nn-blocks-scatter end
                          # nn-blocks-scan begin: Session.scan over a captured cell, one seeded step
                          'ops-scan-cell',
                          # nn-blocks-scan end
                          # nn-blocks-cbw begin: a user-defined backward rule (Session.custom_op), seconds
                          'nn-cbw-custom-vjp',
                          # nn-blocks-cbw end
                          # p090n-gradcheck: ops.gradcheck, one call per check, seconds
                          'nn-gradcheck',
                          # batch-source: streamed batches, a mid-epoch one-call checkpoint, a fresh-process resume
                          'ops-batch-source-resume',
                          # session-ops-verify begin: the data-driven composed-model cases (verify_reference/composed-*.json)
                          'ops-composed-cases',
                          # session-ops-verify end
                          # session-ops-resize begin: Session interpolate, pixel (un)shuffle, pad modes, one backward each
                          'ops-resize',
                          # session-ops-resize end
                          # session-ops-conv begin: ops.Session conv1d / conv2d dilated / conv3d / conv_transpose, one seeded backward
                          'ops-conv-layers',
                          # session-ops-conv end
                          # session-ops-pool begin: Session pools (window and adaptive), one seeded step each
                          'ops-pool-window', 'ops-pool-adaptive',
                          # session-ops-pool end
                          # session-ops-rest begin: Sequential's norms, activations, attention, losses and SSM scans as
                          # Session ops, one seeded backward each
                          'ops-layer-norms', 'ops-layer-activations', 'ops-public-tensor-math', 'ops-public-control-graph', 'ops-layer-attention',
                          'ops-layer-losses', 'ops-layer-ctc', 'ops-layer-ssm',
                          # lane w3i11-endpoints: topk, gather, logsumexp, sequence_mask, checkpoint
                          'ops-select-reduce',
                          # session-ops-rest end
                          # scvi-1 begin: the special-function family, one seeded backward and a three-step fit
                          'ops-special-count',
                          # scvi-1 end
                          'ops-flip',  # nn-3d-infer
                          # scvi-2 begin: seeded draws, and SCVI's seeded fits
                          'ops-count-samplers', 'neural-scvi',
                          # scvi-2 end
                          # gnn-edge-1 begin: message passing with edge features, one seeded backward each and a fit
                          'ops-gnn-nn-conv',
                          'ops-gnn-dmpnn',
                          'ops-gnn-mesh-block',
                          # gnn-edge-1 end
                          'ops-spectral',  # lane fft-2: the spectral family and AFNO2D, one seeded backward and a fit
                          ))
# These fixtures use loaded weights or inspect configuration without training.
NEURAL_INFERENCE = frozenset(('hf-causal-lm', 'byte-lm-host-infer',
                              'byte-lm-host-infer-threaded', 'language-model-config',
                              'hf-causal-lm-stream',
                              # lane verify-coverage-owed (2026-10-21): seeded weights,
                              # decode or forward only, no training
                              'mamba2-decode-session', 'mamba3-decode-session',
                              'training-mlp-sessions',
                              # lane verify-gaps-20261022: loaded weights, decode only
                              'hf-causal-lm-text',
                              # fixed15-parts-verify (2026-11-25): loaded weights, forward only, per-part profile
                              'numeric-profile-parts'))


def neural_training_lanes(harness, surface):
    lanes = set()
    for family in surface.FAMILIES:
        declared = set(family['training_lanes'])
        if family['family'] in NEURAL_FAMILIES:
            lanes.update(declared)
        elif family['family'] == 'x_sequence':
            lanes.update(declared - CLASSICAL_SEQUENCE)
    return lanes.intersection(harness.LANES) - NEURAL_INFERENCE - ROUTINE_TAPE


def select(harness, surface, lanes, *, profile='classic', asked=()):
    if profile not in PROFILES:
        raise ValueError(f'unknown verification profile {profile!r}; choose one of {PROFILES}')
    training = neural_training_lanes(harness, surface)
    if profile == 'all':
        allowed = set(harness.LANES)
    elif profile == 'neural':
        allowed = training
    else:
        allowed = set(harness.LANES) - training
    wrong = set(asked) - allowed
    if wrong:
        hint = 'use --neural or --all for them' if profile == 'classic' else 'use --classic or --all for them'
        raise ValueError(f'lanes outside the {profile} verification profile: {sorted(wrong)}; {hint}')
    selected = [lane for lane in lanes if lane in allowed]
    return selected, dict(
        name=profile,
        description=dict(
            classic='classical training and inference, plus bundled saved-model inference; neural training excluded',
            neural='neural training and backward/optimizer fixtures',
            all='classical training and inference, bundled saved-model inference, and neural training and '
                'backward/optimizer fixtures')[profile],
        selected_lanes=selected,
        excluded_neural=sorted(training) if profile == 'classic' else [],
        neural_command='python -m mojolearn verify --neural',
        all_command='python -m mojolearn verify --all',
        loaded_neural_inference_command='python -m mojolearn verify-causal-lm')
