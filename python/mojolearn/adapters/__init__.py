# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Verification: the Torch and MAX adapters (adapters/, python/mojolearn/adapters/, the wheels'
# _adapters/) are the SAME API in another format: front-ends over the kernels the Python API calls,
# computing nothing of their own. They get NO identity lanes, NO verifier rows and NO sabotage arms
# (Andrew, 2026-10-24; AGENTS.md "Framework adapters are the same API in another format"). Their
# qualification is the installed-wheel smoke on each vendor (tools/adapter_wheel_smoke.py, run by
# the release gate).
"""Optional PyTorch and MAX adapters.

``mojolearn.import_model(path).run_torch`` executes an exported graph with
PyTorch tensors. ``mojolearn.adapters.torch`` registers
``torch.ops.mojolearn.train``, which fits a mojolearn Sequential model in
one call. ``mojolearn.adapters.max`` gives a MAX graph the same whole-model
training as the ``mojolearn_train`` and ``mojolearn_train_resume``
operations. The files ship in the mojolearn GPU wheels.

Importing ``mojolearn`` never imports PyTorch or MAX: each adapter loads only
when its module is imported, and refuses with an install hint when its
framework is missing (``pip install "mojolearn[torch]"``,
``pip install "mojolearn[max]"``).

``mojolearn.adapters.dataframe`` returns a transformer's or predictor's
result as the pandas, Polars or pyarrow table or column kind of its input,
with column names. It needs no extra: it works with the library the input
came from, and imports none of them itself.
"""

__all__ = []
