# SPDX-License-Identifier: Apache-2.0
"""THE GRAPH FAMILY'S X-SHAPE ADMISSION, a LEAF (sub-lane split-stack-nbr, round 3, 2026-12-08). Moved unchanged out of
x_neighbors/graph_member.mojo (which imports every name back): the kinds, their public names, the lifecycle's
refusal wording and `graph_member_admit_shape`, the shape check the host door (core/member_host_surface.mojo
`member_host_admit_shape`) asks once per public fit. The shared door then reaches these few compares and texts, not
the Graph member and the x_neighbors runtime it drives. No call added: the same functions, in a smaller module.
"""
from core.member_abi import MemberMatrix
from core.tensor_view import shape_text
from core.member_csr_input import member_csr_given
from neighbors.neighbors_graph_run import xn_graph_square_check

# ---- the kinds (core/schema/graph.json "kind", NEW word 0)
comptime GRAPH_KIND_PAGERANK = 0
comptime GRAPH_KIND_LOUVAIN = 1
comptime GRAPH_KIND_LEIDEN = 2
comptime GRAPH_KIND_PAGA = 3
comptime GRAPH_KIND_PHENOGRAPH = 4
comptime GRAPH_KIND_COUNT = 5


def graph_kind_name(kind: Int) -> String:
    """The public class of a GRAPH kind (the refusal texts)."""
    if kind == GRAPH_KIND_PAGERANK:
        return String("PageRank")
    if kind == GRAPH_KIND_LOUVAIN:
        return String("Louvain")
    if kind == GRAPH_KIND_LEIDEN:
        return String("Leiden")
    if kind == GRAPH_KIND_PAGA:
        return String("PAGA")
    return String("PhenoGraph")


def _lifecycle_refusal(error: Error, name: String, rows: Int, cols: Int) -> Error:
    """The Python lifecycle's wording of a fit refusal (bindings/neighbors_public_lifecycle_pyapi_door.mojo:395-430
    `neighbors_public_refusal`; PageRank, Louvain, Leiden and PAGA run inside it, bindings/
    family_public_lifecycle_run.mojo:87-105): a device fault stays as it is; any other refusal not of the six
    excluded classes, on X of one row (one column), reads "ValueError: <Name> cannot be fit on n_samples=1: <text>"
    ("n_features=1"); else unchanged. Refusal path only: two compares and a few text searches, once per refused fit."""
    var text = String(error)
    for fault in ["device_context", "CUDA", "HIP", "hipError", "Metal", "MTL"]:  # small-loop(device errors stay native)
        if text.find(fault) >= 0:
            return Error(text)
    var value_error = (not text.startswith("TypeError:") and not text.startswith("RuntimeError:")
        and not text.startswith("ImportError:") and not text.startswith("AttributeError:")
        and not text.startswith("OverflowError:") and not text.startswith("IndexError:"))
    if rows == 1 and value_error:
        return Error("ValueError: " + name + " cannot be fit on n_samples=1: " + text)
    if cols == 1 and value_error:
        return Error("ValueError: " + name + " cannot be fit on n_features=1: " + text)
    return Error(text)


def graph_member_admit_shape(kind: Int, x: MemberMatrix) raises:
    """THE X-SHAPE PART of a GRAPH fit, for the host door's `member_host_admit_shape` (core/member_host_surface.mojo;
    audit-p3-n-graph-RESULT.md SHARED NEED 2) in place of the generic empty-X words: where the Python door admits the
    graph, before the parameters it reads after it (the FIT_X / FIT_XY stages). A sparse X: square (the stored shape,
    `_csr_lists`); a dense one: empty in `admit_family`'s words, then square for an adjacency (kinds 0-3). The member
    repeats both (a caller of raw NEW words skips the door). PageRank / Louvain / Leiden / PAGA refusals here read as
    the lifecycle words them (`_lifecycle_refusal`). Once per public fit: a few compares."""
    var sparse = member_csr_given(x)
    if not sparse:
        _graph_empty_check(x)  # the lifecycle's own admission: before its wrapper (never reworded)
    if not sparse and kind == GRAPH_KIND_PHENOGRAPH:
        return
    try:
        xn_graph_square_check(x.rows, x.cols)
    except error:
        if kind == GRAPH_KIND_PHENOGRAPH:
            raise error^
        raise _lifecycle_refusal(error, graph_kind_name(kind), x.rows, x.cols)


def _graph_empty_check(x: MemberMatrix) raises:
    """A dense X with no row or no column, refused in `admit_family`'s words under the name "X" (bindings/
    admitted_family_door.mojo:134-142; the lifecycle's admission of PageRank / Louvain / Leiden / PAGA, bindings/
    family_public_lifecycle_pyapi_door.mojo:163, before the door's own; PhenoGraph's door admits "X"). Outside the
    lifecycle's refusal wrapper, as the Python begin step is."""
    if x.rows <= 0 or x.cols <= 0:
        var shape: List[Int] = [x.rows if x.rows > 0 else 0, x.cols if x.cols > 0 else 0]
        var text = shape_text(shape)
        var what = String("feature(s)") if shape[0] != 0 else String("sample(s)")
        raise Error("mojolearn: X is empty, shape " + text + ": Found array with 0 " + what + " (shape=" + text
            + ") while a minimum of 1 is required.")
