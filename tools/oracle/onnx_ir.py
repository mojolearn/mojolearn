# SPDX-License-Identifier: Apache-2.0
"""The import graph's record classes as the ONNX reader and resolve ORACLES build them (lane parity-tests,
2026-12-09): plain Python dataclasses with the fields and the refusal words of the old package's
importers._graph (GraphIR, Node, TensorInfo, Resolved) and importers.UnsupportedModel (e8b04101e1^
bindings/mojolearn/importers/_graph.py; its message is the old door's, bindings/autograd_graph_metadata_pyapi_door.mojo
`_message`). The old oracles imported those from the old package; that package is gone and is never imported (AGENTS.md
"The old Python-only code is not used"), so the oracles (tools/oracle/onnx_reader_oracle.py,
onnx_resolve_oracle.py) take these. A testing tool: never imported by the product or by a test."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TensorInfo:
    """An initializer or a constant: name, dtype, static shape and its raw little-endian row-major bytes."""
    name: str
    dtype: str
    shape: tuple
    data: object = None  # memoryview | bytes | None


@dataclass(frozen=True)
class Node:
    """One operation in ONNX's vocabulary. ``inputs`` holds "" for an absent optional input."""
    op: str
    domain: str
    name: str
    inputs: tuple
    outputs: tuple
    attrs: dict = field(default_factory=dict)


@dataclass
class GraphIR:
    """A model: graph inputs and outputs as ``(name, dtype, shape)`` with symbolic axes as str, nodes in
    topological order, initializers by name, and the source for messages."""
    opset: int
    inputs: tuple
    outputs: tuple
    nodes: tuple
    initializers: dict
    source: str


@dataclass
class Resolved:
    """Every value's static shape and dtype, the folded integers, the nodes without a shape rule and the problems."""
    shapes: dict
    dtypes: dict
    folded: dict
    no_rule: tuple
    problems: tuple


class UnsupportedModel(ValueError):
    """The model uses constructs the import does not support. ``problems`` lists every one, in graph order, as
    ``(node_or_value_name, op_or_None, reason)``. The message is the old door's (`_message`): "<n> node(s)|item(s) of
    <basename> cannot be imported:" then one line per problem."""

    def __init__(self, source, problems):
        self.source = str(source)
        self.problems = tuple(tuple(p) for p in problems)
        nodes = all(p[1] is not None for p in self.problems)
        noun = ("node" if nodes else "item") + ("" if len(self.problems) == 1 else "s")
        base = self.source.rsplit("/", 1)[-1] or self.source
        text = f"{len(self.problems)} {noun} of {base} cannot be imported:"
        for name, op, why in self.problems:
            text += f"\n  {name}" + (f" ({op})" if op is not None else "") + f": {why}"
        super().__init__(text)
