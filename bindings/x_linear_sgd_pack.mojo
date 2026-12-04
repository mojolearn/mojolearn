# SPDX-License-Identifier: Apache-2.0
# PACK of the online fits: the flat float32
# result of x_linear/door_run.mojo `xl_fit_run` becomes the fitted
# attributes (the names, types, shapes and order the Python wrote), one
# function per public operation; nothing is published before the fit
# returned. UNPACK is bindings/x_linear_sgd_unpack.mojo.
# (no definitions remain; its imports went with them, lane typed-core-L1 wave 4g)


# TOMBSTONE (lane typed-core-L1, wave 4g, 2026-12-04): `_xl_sgd_pack`,
# `xl_fit_sgd_regressor_pack`, `xl_fit_one_class_pack` and
# `xl_fit_sgd_classifier_pack` are deleted: the six Sgd classes PACK as views
# of their member state (providers/python/member_xlinear_boundary_door.mojo
# `_xl_sgd_pack_views`; fit_loop_ from the member's SGD_MEMBER_BLOCK_FIT_LOOP).
# Code recoverable at the parent of this commit.

# TOMBSTONE (lane typed-core-L1, wave 4f, 2026-12-04): `xl_fit_ridge_classifier_pack` is deleted:
# RidgeClassifier PACKs as views of its member state (providers/python/member_xlinear_boundary_door.mojo
# `_xl_classifier_pack_views`). Code recoverable at 0d7b756748.
