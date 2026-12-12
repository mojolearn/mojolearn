"""Immutable tape ownership source contracts; runtime qualification is separate."""
from pathlib import Path
from check_generation_native_boundary import missing_sources  # src/ and the repository root, as the build
ROOT = Path(__file__).resolve().parents[1]


def test_tape_execution_dependencies_resolve():
    for module in ('mamba.native_tape_dispatch',):
        _, failures = missing_sources((module,))
        assert not failures, failures


def test_tape_consumption_and_original_numerical_owners_are_preserved():
    mamba = (ROOT/'src/mamba/native_tape_dispatch.mojo').read_text()
    assert 'tape[].consumed = True' in mamba
    assert 'requires a reserved owner' in mamba
    assert mamba.index('if op == 4:') < mamba.index('if tape[].consumed:')
    # stage retention is the only path since MOJOLEARN_MAMBA3_RETAIN_STAGES_OFF went (53e7d5f787): no force_retain
    assert '_m3_prefill_run(tape[].owner' in mamba and 'force_retain' not in mamba
    assert '_m3_backward_tape_run(tape[].owner, a)' in mamba
    backward = mamba.split('if op != 3')[1]
    assert backward.index('tape[].consumed = True') < backward.index('_m3_backward_tape_run')
    assert 'tape[].owner.usable = False' in backward and 'tape[].owner.release()' in backward


# (The checks of the old package's prefill door and its mamba / transformer bindings went with them.)
# The transformer forward tape (transformer_forward_tape and its owner) is gone
# (TRANSFORMER_FORWARD_TAPE_API, docs/TOMBSTONES.md): a TransformerBlock prefill
# keeps no tape.


def test_transformer_resident_table_preserves_packed_and_plain_native_owners():
    _, failures = missing_sources(('transformer.native_decode_dispatch',))
    assert not failures, failures
    native=(ROOT/'src/transformer/native_decode_dispatch.mojo').read_text()
    for operation in ('open','open_run_int15','export','load'):
        target = '_session_open_run_int15' if operation == 'open_run_int15' else f'_session_{operation}_run'
        assert target + '(owner[]' in native
    # step/decode/forward run on the session the door resolved and pinned once (4006c9b4a0),
    # not through the owner per token.
    for operation in ('step','decode','forward'):
        assert f'_session_{operation}_run(s, x, y' in native
    assert 'BlockOptions.from_params(p, 9)' in native
    assert 'owner[].usable = False' in native
    assert 'owner[].release()' in native
    # The CausalLM descriptor-provider session path (transformer_resident_pyapi.mojo, ops 18-24,
    # the value-handle cache) was deleted by 58fbf80607: sessions are native registry handles.
