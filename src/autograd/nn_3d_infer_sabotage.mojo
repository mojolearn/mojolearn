# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# The sabotage switches of lane nn-3d-infer's arms (2026-11-29; tools/identity_lanes/coverage_sabotage.tsv
# coverage-autograd-nn3d_*). Off in every build; each arm's patch switches one on, so the product build is unchanged.
# The plain name faults the device executor only, _HOST the host executor only.
#   FLIP_STRIDE: rankn_flip copies without reversing (autograd/rankn_layout.mojo): Sequential.flip and
#     ops.Session.flip return their input; lanes sequence-composed-3d-flip and ops-flip move.
#   SWI_FLIPBACK: sliding-window test-time augmentation sums the mirrored predictions without flipping them back
#     (autograd/sliding_window.mojo); lane sequence-sliding-window's mirrored parts move.
#   SWI_WEIGHTS: the Gaussian importance map is replaced by the constant one (autograd/sliding_window.mojo); lane
#     sequence-sliding-window's Gaussian parts move.
from std.sys.compile import is_defined

comptime NN3D_SABOTAGE_FLIP_STRIDE = is_defined["MOJOLEARN_NN3D_SABOTAGE_FLIP_STRIDE"]()
comptime NN3D_SABOTAGE_FLIP_STRIDE_HOST = is_defined["MOJOLEARN_NN3D_SABOTAGE_FLIP_STRIDE_HOST"]()
comptime NN3D_SABOTAGE_SWI_FLIPBACK = is_defined["MOJOLEARN_NN3D_SABOTAGE_SWI_FLIPBACK"]()
comptime NN3D_SABOTAGE_SWI_FLIPBACK_HOST = is_defined["MOJOLEARN_NN3D_SABOTAGE_SWI_FLIPBACK_HOST"]()
comptime NN3D_SABOTAGE_SWI_WEIGHTS = is_defined["MOJOLEARN_NN3D_SABOTAGE_SWI_WEIGHTS"]()
comptime NN3D_SABOTAGE_SWI_WEIGHTS_HOST = is_defined["MOJOLEARN_NN3D_SABOTAGE_SWI_WEIGHTS_HOST"]()
