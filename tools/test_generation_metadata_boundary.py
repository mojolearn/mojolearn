# SPDX-License-Identifier: Apache-2.0
"""Source contracts for the causal LM's typed words; not compiled/runtime evidence.

The checks of the old package's causal LM doors went with those doors. Lane caps-behind-c (2026-12-10): the door's
generation-layer words (src/transformer/generation_metadata.mojo, imported by nothing since bindings/ was deleted) went
too, with their two tests; the decode state's and the program route's paths are the real ones (src/transformer/, the
core.causal_owner root read a path that does not exist).
"""
from pathlib import Path

from check_neural_native_boundary import audit

ROOT = Path(__file__).resolve().parents[1]
OWNER = ROOT / 'src/transformer/causal_owner.mojo'


def test_layer_request_and_route_types_are_native():
    # dw-neural-models (2026-11-21): the typed layer request and route import no Python.
    result = audit(roots=('transformer.causal_layer_run',))
    assert result['passed'], result['failures']
    source = (ROOT / 'src/transformer/causal_layer_run.mojo').read_text()
    assert 'PythonObject' not in source and 'std.python' not in source


def test_model_owner_words_are_native():
    # dw-causal (2026-11-21): the model owner's words and rules import no Python.
    result = audit(roots=('transformer.causal_owner',))
    assert result['passed'], result['failures']
    source = OWNER.read_text()
    assert 'PythonObject' not in source and 'std.python' not in source


def test_decode_state_owner_words_are_native():
    """Lane dw-causal, 2026-11-21 (design 1.2 B): the decode state's words are native."""
    core = OWNER.read_text()
    assert 'from std.python' not in core and 'PythonObject' not in core
    for name in ('struct CausalStateWords', 'struct CausalLayerStateWords', 'struct CausalBufferWords',
                 'def causal_state_admit(', 'def causal_state_buffer_address('):
        assert name in core


def test_program_route_is_typed():
    # lane fixed15-decode: the decision is typed (transformer/causal_owner.mojo `causal_program_route`)
    route = OWNER.read_text().split('def causal_program_route(', 1)[1].split('\ndef ', 1)[0]
    assert 'words.norm_eps' in route and 'words.head_packed' not in route
