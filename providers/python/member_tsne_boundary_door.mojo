# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the Tsne family (TSNE): the META bodies are NOT PUBLISHED.

The member exists (x_ann/tsne_member.mojo, kind 0, published by the two x_ann images; lane typed-core-L5, wave 5)
and the public door runs on it (bindings/mani_tsne_native_unpack.mojo `tsne_operation`). No class carries
`_mojolearn_member = (MEMBER_FAMILY_TSNE, 0)`, so the three bodies below are never reached: the member's NEW words
need n (the 'auto' learning rate, perplexity < n) and the PCA start's n_components check needs d, which a meta
admit (made before X) does not have. A meta caller keeps the estimator's door.
"""
from std.python import PythonObject
from bindings.member_owner_unpack import MemberOwner
from core.member_abi import MemberPlan


def tsne_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator. False: this family has no member entry."""
    return False


def tsne_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model`."""
    raise Error("RuntimeError: mojolearn: the Tsne family has not published its member entry")


def tsne_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan) raises -> Int:
    """UNPACK: a new member state holding the fitted attributes of `model`."""
    raise Error("RuntimeError: mojolearn: the Tsne family has not published its member entry")
