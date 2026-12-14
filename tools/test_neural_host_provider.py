"""CPU provider source contracts; compilation and public runtime stay separate.

The checks of the old package's host bindings and neural doors went with them; the native providers stay checked.
"""
from pathlib import Path
from check_generation_native_boundary import missing_sources  # src/ and the repository root, as the build
ROOT=Path(__file__).resolve().parents[1]


def test_cpu_descriptor_dependencies_resolve():
    seen, failures=missing_sources(('training.neural_host_dispatch',))
    assert not failures, failures
    assert 'training.mojolearn_neural_host_impl' in seen
    assert 'training.native_primitive_dispatch' not in seen
    assert 'transformer.transformer_binding_impl' not in seen
    assert 'mamba.impl.mamba_shell_impl' not in seen


def test_provider_shares_relocated_numerical_functions():
    core=(ROOT/'src/training/mojolearn_neural_host_impl.mojo').read_text()
    provider=(ROOT/'src/training/neural_host_dispatch.mojo').read_text()
    for name in ('_run_forward','_mamba1_run','_mamba2_run','_mamba3_run'):
        assert f'def {name}(' in core
        assert name+'(' in provider
    assert 'Float32(f[0]), Float32(f[1])' in provider
    # op 34 (fixed15) hands the block's parts mask to the shared forward (42b97979ff), ops 4 and 33 parts 0
    # (lane w80-xfmr: the call also hands on weights_admitted, the scan-once word, after the parts mask)
    assert 'opts, parts,' in provider and 'weights_admitted)' in provider


def test_training_hosts_use_their_original_numerical_owners_and_common_transport():
    roots=('mamba.host.native_block_dispatch','transformer.host.native_block_dispatch')
    seen, failures=missing_sources(roots)
    assert not failures, failures
    assert 'mamba.host.mamba_host_shell_impl' in seen
    assert 'transformer.transformer_host_binding_impl' in seen
    assert 'mamba.impl.mamba_shell_impl' not in seen
    assert 'transformer.transformer_binding_impl' not in seen


def test_host_block_entry_has_no_prefill_session():
    source=(ROOT/'src/mamba/host/native_block_dispatch.mojo').read_text()
    # The CPU training image's sessions held only the NN40 owned snapshot and
    # went with it (lane owned-weights-deletion, 2026-11-25): no registry, no
    # owned helper; caps answer 0 and every other session op is unavailable.
    for gone in ('StateRegistry', '_m3_owned_', '_nn40_host_require', 'M3OwnedHostSession'):
        assert gone not in source, gone
    assert 'raise Error("Mamba host provider: unavailable operation")' in source
    assert 'Float32(f[0]), Float32(f[1])' in source
    # The bound is the operation table size (NEURAL_MAMBA_OPERATIONS, 7454253cb5), not a literal.
    for text in ('op >= NEURAL_MAMBA_OPERATIONS', 'result == 0'):
        assert text in source


def test_cpu_mamba_state_operation_runs_the_numerical_owners():
    native=(ROOT/'src/mamba/host/native_block_dispatch.mojo').read_text()
    state=native.split('def mamba_host_state_operation(')[1].split('def mamba_host_state_v1(')[0]
    assert '_mamba1_run(a, p[0], length, width, 0)' in state
    assert '_mamba3_run(a, p[0], length, width, p[tail], p[tail + 1], False)' in state


def test_cpu_training_primitives_share_relocated_public_helpers():
    _, failures=missing_sources(('training.host.native_primitive_dispatch',))
    assert not failures, failures
    core=(ROOT/'src/training/mojolearn_training_host_impl.mojo').read_text()
    provider=(ROOT/'src/training/host/native_primitive_dispatch.mojo').read_text()
    for name in ('embedding_forward','embedding_backward','rms_norm_forward','rms_norm_backward',
                 'linear_forward','linear_backward','accumulate','chunked_lm_head_v2_loss','chunked_lm_head_v2_train'):
        assert f'def {name}_host_into(' in core
        assert f'return {name}_host_into(a,' in provider
    assert 'return optimizer_step_host_into(' in provider
    assert 'return ce_loss_host_into(' in provider
    assert 'op != 25' in provider
