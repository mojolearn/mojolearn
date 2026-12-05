# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Load and run Hugging Face-format causal language models.

Reads ``.safetensors`` checkpoints (single file or sharded) and their
``config.json``, maps the weights onto mojolearn's transformer blocks, and
runs them on the GPU.

- :class:`CausalLM`: embedding, decoder blocks, final norm and head built
  from a checkpoint, with ``forward``, ``allocate_state``, ``step`` and greedy
  ``generate``.
- :class:`Tokenizer`: ``Tokenizer.from_pretrained`` over ``tokenizer.json``
  for byte-level BPE tokenizers, with the pre-tokenization pattern
  (``PATTERNS``: GPT-2, Llama 3, Qwen 2) as a parameter.
- :class:`HFConfig`, :func:`plan_for`, ``FAMILIES``: which ``model_type``
  values are supported (Llama 2/3 and SmolLM, Mistral, Qwen 2, Qwen 3, ...),
  how config fields map onto block options, and which fields are refused by
  name with :class:`UnsupportedModel`.
- :class:`Checkpoint`, :class:`SafetensorsFile`: the ``.safetensors``
  reader; tensors come back as ``mojolearn.Array``.

Examples
--------
>>> from mojolearn import Array
>>> from mojolearn.models import CausalLM, Tokenizer
>>> lm = CausalLM.load("path/to/model", weight_format="bfloat16")
>>> tok = Tokenizer.from_pretrained("path/to/model")
>>> ids = tok.encode("The capital of France is")
>>> out = lm.generate(Array.from_list([ids], "<i4"), 8)
"""
# The option matrix (known model_types, config-field mapping, tensor names,
# refusals by name) is in README.md beside this file and in config.py.
from .config import FAMILIES, HFConfig, ModelPlan, UnsupportedModel, plan_for
from .safetensors import Checkpoint, SafetensorsFile
from .causal_lm import CausalLM, CausalLMState, GenerationStream
# ParallelCausalLM, Tokenizer and PATTERNS are bound on first touch (`_LAZY_EXPORTS`; lane untangle-loads,
# 2026-12-02). Every neural block reaches this package init: its first read of the native neural connection
# imports `models.causal_lm` (`_native_neural_bridge.__getattr__`), and Python runs the package init first. Bound
# here at import, the two names imported the multi-process driver (`_native_process`, the low-bit weights) and
# the tokenizer loader (the tokenizer family's binding) into every neural block's process and map.
# catalog / verify_catalog_entry: listed in docs-site/api_exclude.txt until the first verified catalog
# entry lands; then add them to the docstring above and drop those two lines.
# Catalog verification depends on the optional ops/importer surface. Keep
# its import-time connection lazy, like mojolearn.ops itself, so unrelated
# native models and estimators remain importable without NumPy.

__all__ = ["ParallelCausalLM", "CausalLM", "CausalLMState", "GenerationStream", "Checkpoint", "FAMILIES", "HFConfig", "ModelPlan",
           "PATTERNS", "SafetensorsFile", "Tokenizer", "UnsupportedModel", "catalog", "plan_for",
           "verify_catalog_entry"]


# name -> (module under mojolearn, attribute): the table the export census
# (packaging/native_only/inventory.py) reads to resolve a lazy name.
_LAZY_EXPORTS = {"catalog": ("models._catalog", "catalog"),
                 "verify_catalog_entry": ("models._catalog", "verify_catalog_entry"),
                 "ParallelCausalLM": ("models.parallel_causal_lm", "ParallelCausalLM"),
                 "PATTERNS": ("models.tokenizer", "PATTERNS"),
                 "Tokenizer": ("models.tokenizer", "Tokenizer")}


def __getattr__(name):
    if name in _LAZY_EXPORTS:
        # By name, as the package's first-touch table and the expansion doors load their modules, not by a
        # static import: `_catalog` runs the imported-program provider (`importers/_program.py`, whose import
        # of `ops` loads `_mojolearn_x_sequence` or refuses), so it and the importer modules belong to the
        # neural family (bindings/release_families.json python.rules); `parallel_causal_lm` loads the
        # multi-process driver and `tokenizer` the tokenizer family's binding. This package init is imported
        # by every neural block (above) and also serves the tokenizer loader. Same module objects, same
        # first-touch moment. The module name is read from the table (not a literal), so tools/lane_select.py
        # charges each module to the lanes that name its export (the definition is their seed), never to
        # every importer of this package.
        import importlib
        module, attribute = _LAZY_EXPORTS[name]
        value = getattr(importlib.import_module(__package__.rpartition(".")[0] + "." + module), attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))  # glue: include lazy public module exports
