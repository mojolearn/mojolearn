# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN half of the IsolationForest run door of `bindings/_mojolearn_iforest.mojo`
(wave 8 run split, 2026-11-12): the run's output copies and info words. Moved
whole from `svm/svm_binding_run.mojo` (lane binding-split-1, 2026-11-28) when
IsolationForest left the svm binding; the bodies are that file's, character for
character. Typed Mojo only, no Python import (tools/python_free_dirs.sh)."""
from std.memory import unsafe_memcpy
from core.hostptr import f32_ptr, i32_ptr
from isolation_forest.estimator import IF_WANT_PREDICT, IFRunOutputs


def iforest_resident_info_run(
    res: IFRunOutputs, ip: MutPointer[Float64, MutUntrackedOrigin]
):
    """The resident run's four info words: offset_, max_samples_,
    n_features_in_ and the forest's token."""
    ip.unsafe_store(0, res.offset_)
    ip.unsafe_store(1, Float64(res.max_samples_))
    ip.unsafe_store(2, Float64(res.n_features_in_))
    ip.unsafe_store(3, Float64(res.token))


def iforest_outputs_run(
    res: IFRunOutputs,
    want: Int,
    out_i32_word: Int,
    out_f32_word: Int,
    n_query: Int,
    ip: MutPointer[Float64, MutUntrackedOrigin],
) raises:
    """The refit-per-call run's output (labels for predict, else values)
    and its three info words."""
    if want == IF_WANT_PREDICT:
        var oi = i32_ptr(out_i32_word)
        unsafe_memcpy(dest=oi, src=res.labels.unsafe_ptr(), count=n_query)
    else:
        var of = f32_ptr(out_f32_word)
        unsafe_memcpy(dest=of, src=res.values.unsafe_ptr(), count=n_query)
    ip.unsafe_store(0, res.offset_)
    ip.unsafe_store(1, Float64(res.max_samples_))
    ip.unsafe_store(2, Float64(res.n_features_in_))
