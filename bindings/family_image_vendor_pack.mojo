# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`vendor_used()` of a family whose doors pick, once per call, the image that runs a request (lane PYFIX-E,
2026-12-05): the host column (None) or a GPU image connected at import.

The answer is read from the image the family's own selection returns for the estimator's `device` (the same
admission and the same selection every operation of the family makes, so it names the route the fit took): "cpu"
for the host column, else what the image itself reports: its identity record (core/image_identity.mojo) when it
published one, else its compiled `<stem>_vendor` export (bindings/py_entry_common.mojo `entry_vendor` /
`entry_host_vendor`). Nothing is guessed from the platform or the request. Metadata: no input, in no loop. No module
state.
"""
from std.python import PythonObject
from bindings.py_attr import py_attr
from bindings.py_balanced import py_call
from bindings.image_identity_pack import image_identity_words_of


def family_image_vendor(image: PythonObject, stem: String) raises -> PythonObject:
    """The vendor word of `image` ("cpu" when it is None, the host column). `stem` is the image's export prefix
    (`x_seqmc`, `x_survx`, ...)."""
    if image is None:
        return PythonObject("cpu")
    var text = String()
    var mode = 0
    if image_identity_words_of(image, stem, text, mode):
        return PythonObject(text)
    # By name, as before an image published its record. The callable is a local and the call has no argument, so
    # no borrowed value is in a return-position pack (AGENTS.md part 6, the tail-call rule).
    var probe = py_attr(image, stem + "_vendor")
    var answer = py_call(probe)
    return answer^
