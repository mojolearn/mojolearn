"""Explicit, source-reviewed input variants; unknown frozen-race edits stay refused.

This dispatches the registered full-input variants (classification-full-v1, mlp-full-v1 and control transfers
between them) to their own modules. It does not change constructor settings, numerical code, original races, or
qualification.

old-python-core r4 C1 (2026-12-08): the full raw X-only TSVD corpus projection (tsvd-full-v1) is retired. Its
projector, tools/six_lane_prepare_full_tsvd.py, read its estimator defaults from the old Python package's sources and
required its _mojolearn_* bindings; it was deleted with them (old-python-tools C1, at 78147d0095), and its
registration tool tools/six_lane_register_full_tsvd.py with it here. Its stored results stay in
experiments/six_lane_integration/; a recipe that still registers tsvd-full-v1 is refused, never run unvalidated.
"""

RETIRED_VARIANT = 'tsvd-full-v1'


def original_id(workload_id):
    from six_lane_mlp_variants import SUFFIX as mlp_suffix
    if workload_id.endswith(mlp_suffix):
        return workload_id[:-len(mlp_suffix)]
    from six_lane_classification_variants import SUFFIX as classification_suffix
    if workload_id.endswith(classification_suffix):
        return workload_id[:-len(classification_suffix)]
    return workload_id


def append_registered_cells(cells):
    # Original capped cells remain untouched and independently pending/measured.
    from six_lane_classification_variants import append_registered_cells as append_classification
    from six_lane_mlp_variants import append_registered_cells as append_mlp
    return append_mlp(append_classification(cells))


def validate_variant(facts, cell=None):
    """Validate at materialization, queue creation and inside each actual worker.

    A proposal or a truthy registration field alone never authorizes a changed
    race. Each registered variant rederives its own reviewed contract.
    """
    if facts.get('input_variant_control_transfer'):
        from six_lane_targeted_variants import validate_transfer
        return validate_transfer(facts, cell, validate_variant)
    reg = facts.get('registered_input_variant')
    if reg and reg.get('variant') == 'mlp-full-v1':
        from six_lane_mlp_variants import validate_variant as validate_mlp
        return validate_mlp(facts, cell)
    if reg and reg.get('variant') == 'classification-full-v1':
        from six_lane_classification_variants import validate_variant as validate_classification
        return validate_classification(facts, cell)
    if not reg:
        if facts.get('changes_frozen_race') or '@input=' in facts.get('job', {}).get('workload_id', ''):
            raise ValueError('Unregistered frozen-race change')
        if cell and cell.get('input_variant'):
            raise ValueError('Registered variant facts are missing')
        return
    if reg.get('variant') == RETIRED_VARIANT:
        raise ValueError('The tsvd-full-v1 input variant is retired (its projector went with the old Python package)')
    raise ValueError('Unknown variant or erased frozen-race change marker')
