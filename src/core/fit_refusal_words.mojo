# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FIT REFUSALS' PUBLIC WORDS, a LEAF (lane doors-meta D8, 2026-12-09; deleted-doors-audit-RESULT.md D8).

The deleted Python doors rewrapped a refused FIT of some estimators in scikit-learn's `_sk_validate.reraise` words
before the caller saw it; the C library passed the member's own text. The three forms, each moved from its door:

  fit_lifecycle_refusal(error, name, rows, cols)   the neighbors lifecycle (e8b04101e1^ bindings/
        neighbors_public_lifecycle_pyapi_door.mojo:395-430 `neighbors_public_refusal`, used by the k-NN, radius,
        local-outlier, PCS, ANN, KDE, KMeans, KernelPCA and graph doors): a device fault stays; a refusal of no
        excluded class on X of one row (one column) reads "ValueError: <Name> cannot be fit on n_samples=1: <text>"
        ("n_features=1"); the non-finite form of that door answered only a Python `Exception`, which no C text is
  fit_manifold_refusal(error, name, rows, cols)    the manifold door (e8b04101e1^ bindings/
        manifold_errors_native_unpack.mojo:24-50 and manifold_errors_run.mojo:8-23 `_refinement`; TSNE, Isomap,
        LocallyLinearEmbedding, MDS, ClassicalMDS fits): a ValueError (or an unprefixed text) or ZeroDivisionError on
        one row reads "ValueError: <Name> cannot be fit on n_samples=1: <text without its class>", a ValueError on one
        column "... n_features=1: ..."; every other class, and a device fault, stays
  fit_pls_refusal(error, name, rows, cols)         the PLS door (e8b04101e1^ bindings/pls_boundary_pack.mojo:45-55
        `pls_fit_annotate`): any text but a TypeError / RuntimeError / NotImplementedError / ImportError, a device
        fault or the X non-finite words, on one row (one column), reads "ValueError: <Name> cannot be fit on
        n_samples=1: <text>" ("n_features=1")
  fit_refusal_reworded(error, family, name, rows, cols)   the one dispatch the core's fit edge calls
        (core/member_state_ops.mojo `member_state_fit`) on a REFUSED fit only: the families above, by family word,
        the manifold kinds of XDECOMP by name; every other family's text unchanged

No state; imports nothing but the family words. Cost: refusal path only (a family compare, then a few text tests);
a fit that succeeds pays nothing.
"""
from core.member_families import (
    MEMBER_FAMILY_NEIGHBORS, MEMBER_FAMILY_XNEIGHBORS, MEMBER_FAMILY_KMEANS, MEMBER_FAMILY_DENSITY,
    MEMBER_FAMILY_PLS, MEMBER_FAMILY_TSNE, MEMBER_FAMILY_XDECOMP,
)


def _device_fault(text: String) -> Bool:
    """A device fault's text stays native in every form (the doors' six markers)."""
    for fault in ["device_context", "CUDA", "HIP", "hipError", "Metal", "MTL"]:  # small-loop(the device markers)
        if text.find(fault) >= 0:
            return True
    return False


def _admission_words(text: String) -> Bool:
    """X's admission refusals, which the doors raised BEFORE their rewording try (`family_lifecycle_begin`'s
    admit_x, the manifold door's admission ahead of its `try`): never reworded. The C fit raises them inside the
    one fit edge, so they are told apart by their words."""
    return (text.find("Input X contains NaN or infinity") >= 0 or text.find("Input contains NaN") >= 0
            or text.find("Found array with") >= 0 or text.find("Expected 2D array") >= 0)


def fit_lifecycle_refusal(error: Error, name: String, rows: Int, cols: Int) -> Error:
    """The neighbors lifecycle's wording of a fit refusal (module note). Refusal path only."""
    var text = String(error)
    if _device_fault(text) or _admission_words(text):
        return Error(text)
    var value_error = (not text.startswith("TypeError:") and not text.startswith("RuntimeError:")
        and not text.startswith("ImportError:") and not text.startswith("AttributeError:")
        and not text.startswith("OverflowError:") and not text.startswith("IndexError:"))
    if rows == 1 and value_error:
        return Error("ValueError: " + name + " cannot be fit on n_samples=1: " + text)
    if cols == 1 and value_error:
        return Error("ValueError: " + name + " cannot be fit on n_features=1: " + text)
    return Error(text)


def fit_manifold_refusal(error: Error, name: String, rows: Int, cols: Int) -> Error:
    """The manifold door's wording of a fit refusal (module note). Refusal path only."""
    var text = String(error)
    var kind = 1  # the manifold boundary maps an unprefixed text to ValueError
    var bare = text.copy()
    if text.startswith("ValueError: "):
        bare = String(text[byte=12:])
    elif text.startswith("ZeroDivisionError: "):
        kind = 2
        bare = String(text[byte=19:])
    else:
        for prefix in ["TypeError:", "RuntimeError:", "NotImplementedError:", "OverflowError:", "ImportError:",
                       "AttributeError:", "NotFittedError:", "KeyError:", "IndexError:",
                       "InterruptedError:"]:  # small-loop(the classes the door kept)
            if text.startswith(prefix):
                return Error(text)
    if _device_fault(bare) or _admission_words(bare):
        return Error(text)
    if rows == 1:
        return Error("ValueError: " + name + " cannot be fit on n_samples=1: " + bare)
    if cols == 1 and kind == 1:
        return Error("ValueError: " + name + " cannot be fit on n_features=1: " + bare)
    return Error(text)


def fit_pls_refusal(error: Error, name: String, rows: Int, cols: Int) -> Error:
    """The PLS door's annotation of a fit refusal (module note). Refusal path only."""
    var text = String(error)
    if (_device_fault(text) or text.startswith("TypeError:") or text.startswith("RuntimeError:")
            or text.startswith("NotImplementedError:") or text.startswith("ImportError:")
            or text.startswith("Input X contains NaN or infinity")
            or text.startswith("ValueError: Input X contains NaN or infinity")):
        return Error(text)
    if rows == 1:
        return Error("ValueError: " + name + " cannot be fit on n_samples=1: " + text)
    if cols == 1:
        return Error("ValueError: " + name + " cannot be fit on n_features=1: " + text)
    return Error(text)


def _manifold_name(name: String) -> Bool:
    """The XDECOMP kinds the manifold door served (its operation table: Isomap, LLE, MDS, ClassicalMDS)."""
    return name == "Isomap" or name == "LocallyLinearEmbedding" or name == "MDS" or name == "ClassicalMDS"


def fit_refusal_reworded(error: Error, family: Int, name: String, rows: Int, cols: Int) -> Error:
    """A refused fit's public words by its family (module note); `name` the estimator's public class ("" for a
    state made by raw words: unchanged, no name to say). Refusal path only."""
    if name.byte_length() == 0:
        return Error(String(error))
    if family == MEMBER_FAMILY_TSNE or (family == MEMBER_FAMILY_XDECOMP and _manifold_name(name)):
        return fit_manifold_refusal(error, name, rows, cols)
    if family == MEMBER_FAMILY_PLS:
        return fit_pls_refusal(error, name, rows, cols)
    if (family == MEMBER_FAMILY_NEIGHBORS or family == MEMBER_FAMILY_XNEIGHBORS or family == MEMBER_FAMILY_KMEANS
            or (family == MEMBER_FAMILY_DENSITY and name == "KernelDensity")):
        return fit_lifecycle_refusal(error, name, rows, cols)
    return Error(String(error))


def fit_refusal_family(family: Int) -> Bool:
    """Whether `fit_refusal_reworded` may reword a refusal of `family` (the fit edge asks it before it reads the
    estimator's name: one compare chain on a refused fit)."""
    return (family == MEMBER_FAMILY_TSNE or family == MEMBER_FAMILY_XDECOMP or family == MEMBER_FAMILY_PLS
            or family == MEMBER_FAMILY_NEIGHBORS or family == MEMBER_FAMILY_XNEIGHBORS
            or family == MEMBER_FAMILY_KMEANS or family == MEMBER_FAMILY_DENSITY)
