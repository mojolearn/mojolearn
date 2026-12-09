# SPDX-License-Identifier: Apache-2.0
"""Source contracts for generation admission; not compiled/runtime evidence.

The checks of the old package's causal LM doors went with those doors; the core's typed owner, metadata and layer
request stay checked here.
"""
from pathlib import Path

from check_neural_native_boundary import NATIVE_ROOTS, audit

ROOT = Path(__file__).resolve().parents[1]
NATIVE = (ROOT / 'src/core/generation_metadata.mojo').read_text()


def test_native_metadata_dependency_closure_is_enforced():
    assert 'transformer.generation_metadata' in NATIVE_ROOTS
    result = audit(roots=('transformer.generation_metadata',))
    assert result['passed'], result['failures']
    assert 'PythonObject' not in NATIVE


def test_layer_request_and_route_types_are_native():
    # dw-neural-models (2026-11-21): the typed layer request and route import no Python.
    result = audit(roots=('transformer.causal_layer_run',))
    assert result['passed'], result['failures']
    source = (ROOT / 'src/transformer/causal_layer_run.mojo').read_text()
    assert 'PythonObject' not in source and 'std.python' not in source


def test_model_owner_words_are_native():
    # dw-causal (2026-11-21): the model owner's words and rules import no Python.
    result = audit(roots=('core.causal_owner',))
    assert result['passed'], result['failures']
    source = (ROOT / 'src/transformer/causal_owner.mojo').read_text()
    assert 'PythonObject' not in source and 'std.python' not in source


def test_native_template_keeps_mutable_progress():
    for assignment in ('result[0] = batch', 'result[1] = length',
                       'result[7] = capacity', 'result[8] = cached'):
        assert assignment in NATIVE


def test_decode_state_owner_words_are_native():
    """Lane dw-causal, 2026-11-21 (design 1.2 B): the decode state's words are native."""
    core = (ROOT / 'src/core/causal_owner.mojo').read_text()
    assert 'from std.python' not in core and 'PythonObject' not in core
    for name in ('struct CausalStateWords', 'struct CausalLayerStateWords', 'struct CausalBufferWords',
                 'def causal_state_admit(', 'def causal_state_buffer_address('):
        assert name in core


def test_program_route_is_typed():
    # lane fixed15-decode: the decision is typed (core/causal_owner.mojo `causal_program_route`)
    route = (ROOT / 'src/core/causal_owner.mojo').read_text().split('def causal_program_route(', 1)[1].split('\ndef ', 1)[0]
    assert 'words.norm_eps' in route and 'words.head_packed' not in route
