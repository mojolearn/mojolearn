# SPDX-License-Identifier: Apache-2.0
"""THE MOJO ADAPTER'S HAND-WRITTEN ESTIMATOR: MinMaxScaler only (lane MOJOAPI, 2026-12-05; trimmed by lane
ADAPTER-GEN). Every estimator the core schema describes (core/schema/*.json) is GENERATED from
capi/mojolearn_api.json into mojo_api/estimators_generated.mojo (python3 tools/ops/gen_adapters.py --lang mojo),
made by name from the core's defaults, checks and texts; the hand-written StandardScaler, KMeans,
LinearRegression, Ridge and RandomForest* structs that were here are deleted (they hand-wrote signatures, defaults
and word positions).

MinMaxScaler stays here until its schema exists: its `feature_range=(0, 1)` is a TUPLE, which the schema's value
kinds (int, float, bool, str, None) cannot carry yet (adapter-gen-RESULT.md, findings). Its words are the
library's defaults (core/member_host_surface.mojo `member_host_defaults`) with the arguments written into the
family's documented positions (core/scaler_member.mojo).
"""
from core.member_abi import MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM, MemberMatrix
from core.member_families import MEMBER_FAMILY_SCALER
from core.member_host_surface import member_host_defaults
from mojo_api.member import Member, f32_matrix, apply_float32


struct MinMaxScaler(Movable):
    """sklearn's MinMaxScaler(feature_range=(0, 1), clip=False)."""

    var member: Member

    def __init__(out self, lower: Float64 = 0.0, upper: Float64 = 1.0, clip: Bool = False) raises:
        var words = member_host_defaults(MEMBER_FAMILY_SCALER, 1)
        words[1] = 1.0 if clip else 0.0
        words[3] = lower
        words[4] = upper
        self.member = Member(MEMBER_FAMILY_SCALER, words)

    def fit(mut self, x: List[Float32], rows: Int, cols: Int) raises:
        self.member.fit(f32_matrix(x, rows, cols, "X"), MemberMatrix(), MemberMatrix(), 0)

    def transform(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Float32]:
        return apply_float32(self.member, MEMBER_OP_TRANSFORM, x, rows, cols)

    def inverse_transform(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Float32]:
        return apply_float32(self.member, MEMBER_OP_INVERSE_TRANSFORM, x, rows, cols)
